// SPDX-License-Identifier: GPL-2.0-or-later
// See hv.h.
#define _GNU_SOURCE
#include "hv.h"
#pragma GCC diagnostic ignored "-Wunused-const-variable"
#include "../screen/screen_cs.inc" // of it: part.comp

#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define VA_HV 0x1000000000ull // from here on, never used twice
#define BINDINGS 128u
#define TABLE (4096u + 32u * (BINDINGS - 64u))
// FSR 3's numbers go in thousands by kind (samplers from 1000, images to write 2000, constants 3000): into our 128 with them, and
// the same in the programs (hv_program). The upscaler's own stay as they are.
static uint32_t Slot(uint32_t b) {
	return b < BINDINGS ? b : b >= 1000 && b < 1004 ? b - 1000 + 60 : b >= 2000 && b < 2048 ? b - 2000 + 64 : b >= 3000 && b < 3016 ? b - 3000 + 112 : BINDINGS;
}
#define AT(b) ((b) < 64u ? 32u * (b) : 4096u + 32u * ((b) - 64u)) // ../aco/ps4_aco.c: SLOT_AT

typedef struct Mem { Bo bo; struct Mem* next; } Mem;
typedef struct { uint64_t size; Mem* mem; uint64_t at; } Buf;
typedef struct { Img i; uint64_t size; VkFormat format; Mem* mem; bool ours; } Image; // OURS: made by hv_wrap
typedef struct { uint32_t n; VkDescriptorSetLayoutBinding b[BINDINGS]; uint32_t sampler[BINDINGS][4]; bool fixed[BINDINGS]; } Layout;
typedef struct { const Layout* l; uint32_t top, t[TABLE / 4]; uint64_t base[BINDINGS]; uint32_t range[BINDINGS]; } Set;
typedef struct { uint32_t n; Set s[]; } Pool;
typedef struct { size_t bytes; uint32_t c[]; } Module;
typedef struct { GpuProg p; Mem* code; } Pipe;

static struct {
	pthread_mutex_t lock;
	uint64_t va;
	Mem*     mem;
	bool     bad;
	char     server[512], lib[512];
	int      fd;
	pid_t    pid;
	const Pipe* pipe;
	uint32_t users;
} v = {.lock = PTHREAD_MUTEX_INITIALIZER, .va = VA_HV, .fd = -1};

static VkResult No(const char* what) {
	v.bad = true;
	fprintf(stderr, "[helix] not handled: %s\n", what);
	return VK_ERROR_FEATURE_NOT_PRESENT;
}

// ---- memory
static Mem* MemNew(uint64_t size, int where, bool cpu) {
	Mem* m = calloc(1, sizeof *m);
	if (!m) return NULL;
	pthread_mutex_lock(&v.lock);
	const uint64_t va = v.va;
	v.va += (size + 0x1fffff) & ~0x1fffffull;
	pthread_mutex_unlock(&v.lock);
	if (GpuMake(&m->bo, size, va, where, cpu)) return free(m), NULL;
	pthread_mutex_lock(&v.lock);
	m->next = v.mem, v.mem = m;
	pthread_mutex_unlock(&v.lock);
	return m;
}
static void MemFree(Mem* m) {
	if (!m) return;
	pthread_mutex_lock(&v.lock);
	for (Mem** p = &v.mem; *p; p = &(*p)->next)
		if (*p == m) { *p = m->next; break; }
	pthread_mutex_unlock(&v.lock);
	GpuFree(&m->bo);
	free(m);
}

// ---- the compiler, a program of its own (../shadow/bcps_aco_server.c): what it cannot compile ends it and not us
static void ServerEnd(void) {
	if (v.fd >= 0) close(v.fd);
	if (v.pid > 0) kill(v.pid, SIGKILL), waitpid(v.pid, NULL, 0);
	v.fd = -1, v.pid = 0;
}
static int ServerStart(void) {
	extern char** environ;
	int s[2];
	if (v.fd >= 0) return 0;
	if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, s)) return -1;
	posix_spawn_file_actions_t a;
	posix_spawn_file_actions_init(&a);
	posix_spawn_file_actions_adddup2(&a, s[1], 0), posix_spawn_file_actions_adddup2(&a, s[1], 1);
	posix_spawnattr_t at;
	posix_spawnattr_init(&at);
	sigset_t none, all;
	sigemptyset(&none), sigfillset(&all);
	posix_spawnattr_setsigmask(&at, &none), posix_spawnattr_setsigdefault(&at, &all);
	posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
	char* arg[] = {v.server, v.lib, NULL};
	const int r = posix_spawn(&v.pid, v.server, &a, &at, arg, environ);
	posix_spawn_file_actions_destroy(&a), posix_spawnattr_destroy(&at);
	close(s[1]);
	if (r) return close(s[0]), v.pid = 0, fprintf(stderr, "[helix] %s: %s\n", v.server, strerror(r)), -1;
	v.fd = s[0];
	return 0;
}
static bool Xfer(void* p, size_t n, bool out) {
	for (char* c = p; n;) {
		const ssize_t r = out ? send(v.fd, c, n, MSG_NOSIGNAL) : read(v.fd, c, n);
		if (r <= 0) return false;
		c += r, n -= (size_t)r;
	}
	return true;
}
int hv_program(const uint32_t* spv, size_t words, bool wave32, GpuProg* p, Bo* code) {
	if (ServerStart()) return -1;
	uint32_t q[4] = {0x31434142u, (uint32_t)words, 0, 0}, h[4];
	uint32_t* own = NULL;
	for (size_t i = 5; i < words && spv[i] >> 16; i += spv[i] >> 16) { // OpDecorate X Binding N
		if (spv[i] != (4u << 16 | 71u) || i + 3 >= words || spv[i + 2] != 33 || spv[i + 3] < BINDINGS) continue;
		if (!own && !(own = malloc(words * 4))) return -1;
		if (own && spv != own) memcpy(own, spv, words * 4), spv = own;
		own[i + 3] = Slot(spv[i + 3]);
	}
	memcpy(&q[3], wave32 ? "cs32" : "cs\0", 4);
	const bool sent = Xfer(q, sizeof q, true) && Xfer((void*)spv, words * 4, true);
	free(own);
	if (!sent || !Xfer(h, sizeof h, false) || h[0] != q[0] || h[2] > 1u << 20 || h[3] > 1u << 22) {
		ServerEnd();
		return fprintf(stderr, "[helix] the compiler gave up on a program of %zu words\n", words), -1;
	}
	char* text = calloc(1, h[2] + 1u);
	uint32_t* c = malloc(h[3] * 4 + 4);
	int r = -1;
	if (text && c && Xfer(text, h[2], false) && Xfer(c, (size_t)h[3] * 4, false)) {
		const char *a = strstr(text, "\nrsrc1 "), *g = strstr(text, "\nnum_thread "), *w = strstr(text, "\nwave_size ");
		if (!h[1]) fprintf(stderr, "[helix] a program is not compiled: %s\n", text);
		else if (!a || !g || !w || sscanf(a, "\nrsrc1 %x\nrsrc2 %x\nrsrc3 %x", &p->rsrc[0], &p->rsrc[1], &p->rsrc[2]) != 3 || sscanf(g, "\nnum_thread %x %x %x", &p->group[0], &p->group[1], &p->group[2]) != 3) fprintf(stderr, "[helix] the compiler's answer is not understood\n");
		else if ((atoi(w + 11) == 32) != wave32) fprintf(stderr, "[helix] another wave size than asked for\n");
		else r = 0;
	} else ServerEnd();
	if (!r) {
		Mem* m = MemNew(h[3] * 4 + 512, GPU_GTT, true);
		if (m) memcpy(m->bo.cpu, c, (size_t)h[3] * 4), p->c = NULL, p->bytes = h[3] * 4, p->wave32 = wave32, p->va = m->bo.va, *code = m->bo;
		else r = -1;
	}
	free(text), free(c);
	return r;
}

// ---- the functions
#define DEV VkDevice d
#define ALLOC const VkAllocationCallbacks* a
#define UNUSED (void)d, (void)a
#define NEW(type, out, handle) type* o = calloc(1, sizeof *o); if (!o) return VK_ERROR_OUT_OF_HOST_MEMORY; *out = (handle)(uintptr_t)o
#define THE(type, h) ((type*)(uintptr_t)(h))

static void GetPhysicalDeviceMemoryProperties(VkPhysicalDevice p, VkPhysicalDeviceMemoryProperties* o) {
	(void)p;
	memset(o, 0, sizeof *o);
	o->memoryTypeCount = 2, o->memoryHeapCount = 1;
	o->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	o->memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
	o->memoryHeaps[0] = (VkMemoryHeap){4ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
}
static void GetPhysicalDeviceFeatures2(VkPhysicalDevice p, VkPhysicalDeviceFeatures2* o) {
	(void)p;
	memset(&o->features, 0, sizeof o->features);
	o->features.shaderInt16 = o->features.shaderInt64 = o->features.shaderStorageImageWriteWithoutFormat = o->features.shaderStorageImageReadWithoutFormat = o->features.shaderStorageImageExtendedFormats = 1;
	for (VkBaseOutStructure* b = o->pNext; b; b = b->pNext) switch ((int)b->sType) {
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: { VkPhysicalDeviceShaderFloat16Int8Features* f = (void*)b; f->shaderFloat16 = f->shaderInt8 = 1; break; }
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: { VkPhysicalDeviceSubgroupSizeControlFeatures* f = (void*)b; f->subgroupSizeControl = f->computeFullSubgroups = 1; break; }
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: ((VkPhysicalDeviceShaderIntegerDotProductFeatures*)b)->shaderIntegerDotProduct = 1; break;
	default: fprintf(stderr, "[helix] unknown question about features: %d\n", (int)b->sType); // its answer stays as the asker set it: no
	}
}
static void GetPhysicalDeviceProperties2(VkPhysicalDevice p, VkPhysicalDeviceProperties2* o) {
	(void)p;
	VkPhysicalDeviceProperties* const q = &o->properties;
	memset(q, 0, sizeof *q);
	q->apiVersion = VK_API_VERSION_1_3, q->vendorID = 0x1002, q->deviceID = 0x13fe, q->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
	strcpy(q->deviceName, "AMD BC-250 (BCPS)");
	VkPhysicalDeviceLimits* const l = &q->limits;
	l->maxImageDimension2D = 16384, l->maxUniformBufferRange = l->maxStorageBufferRange = ~0u, l->maxPushConstantsSize = 0, l->maxMemoryAllocationCount = 4096;
	l->bufferImageGranularity = 1, l->maxBoundDescriptorSets = 1, l->minUniformBufferOffsetAlignment = l->minStorageBufferOffsetAlignment = 4, l->minMemoryMapAlignment = 4096;
	l->maxComputeSharedMemorySize = 65536, l->maxComputeWorkGroupInvocations = 1024, l->timestampPeriod = 10, l->nonCoherentAtomSize = 64;
	l->optimalBufferCopyOffsetAlignment = l->optimalBufferCopyRowPitchAlignment = 1;
	l->maxPerStageDescriptorSampledImages = l->maxPerStageDescriptorStorageImages = l->maxPerStageDescriptorStorageBuffers = l->maxPerStageDescriptorUniformBuffers = l->maxPerStageDescriptorSamplers = l->maxPerStageResources = BINDINGS;
	for (int i = 0; i < 3; i++) l->maxComputeWorkGroupCount[i] = 65535, l->maxComputeWorkGroupSize[i] = 1024;
	for (VkBaseOutStructure* b = o->pNext; b; b = b->pNext) switch ((int)b->sType) {
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: { VkPhysicalDeviceSubgroupProperties* f = (void*)b; f->subgroupSize = 64, f->supportedStages = VK_SHADER_STAGE_COMPUTE_BIT, f->supportedOperations = 0xff, f->quadOperationsInAllStages = 0; break; }
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: { VkPhysicalDeviceSubgroupSizeControlProperties* f = (void*)b; f->minSubgroupSize = 32, f->maxSubgroupSize = 64, f->maxComputeWorkgroupSubgroups = ~0u, f->requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT; break; }
	case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: { // Mesa's compiler makes the code, as with RADV
		VkPhysicalDeviceDriverProperties* f = (void*)b;
		f->driverID = VK_DRIVER_ID_MESA_RADV, f->conformanceVersion = (VkConformanceVersion){0, 0, 0, 0};
		strcpy(f->driverName, "BCPS"), strcpy(f->driverInfo, "ACO, no Vulkan driver");
		break;
	}
	default: fprintf(stderr, "[helix] unknown question about the device: %d\n", (int)b->sType);
	}
}

static VkResult AllocateMemory(DEV, const VkMemoryAllocateInfo* i, ALLOC, VkDeviceMemory* out) {
	UNUSED;
	Mem* m = MemNew(i->allocationSize, i->memoryTypeIndex ? GPU_GTT : GPU_GTT_WC, i->memoryTypeIndex == 1);
	*out = (VkDeviceMemory)(uintptr_t)m;
	return m ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
static void FreeMemory(DEV, VkDeviceMemory m, ALLOC) { UNUSED, MemFree(THE(Mem, m)); }
static VkResult MapMemory(DEV, VkDeviceMemory m, VkDeviceSize at, VkDeviceSize n, VkMemoryMapFlags f, void** p) {
	(void)d, (void)n, (void)f;
	if (!THE(Mem, m)->bo.cpu) return VK_ERROR_MEMORY_MAP_FAILED;
	*p = THE(Mem, m)->bo.cpu + at;
	return VK_SUCCESS;
}
static VkResult CreateBuffer(DEV, const VkBufferCreateInfo* i, ALLOC, VkBuffer* out) { UNUSED; NEW(Buf, out, VkBuffer); o->size = i->size; return VK_SUCCESS; }
static void DestroyBuffer(DEV, VkBuffer b, ALLOC) { UNUSED, free(THE(Buf, b)); }
static void GetBufferMemoryRequirements(DEV, VkBuffer b, VkMemoryRequirements* r) { (void)d; *r = (VkMemoryRequirements){(THE(Buf, b)->size + 255) & ~255ull, 256, 3}; }
static VkResult BindBufferMemory(DEV, VkBuffer b, VkDeviceMemory m, VkDeviceSize at) { (void)d; THE(Buf, b)->mem = THE(Mem, m), THE(Buf, b)->at = at; return VK_SUCCESS; }

static int Format(VkFormat f) {
	switch (f) {
	case VK_FORMAT_R8G8B8A8_UNORM: return G_RGBA8;
	case VK_FORMAT_R16G16B16A16_SFLOAT: return G_RGBA16F;
	case VK_FORMAT_R32G32_SFLOAT: return G_RG32F;
	case VK_FORMAT_R32_SFLOAT: return G_R32F;
	case VK_FORMAT_R32_UINT: return G_R32UI;
	case VK_FORMAT_R16G16_SFLOAT: return G_RG16F;
	case VK_FORMAT_R8_UNORM: return G_R8;
	case VK_FORMAT_R8G8_UNORM: return G_RG8;
	case VK_FORMAT_R16_SFLOAT: return G_R16F;
	case VK_FORMAT_R32G32B32A32_SFLOAT: return G_RGBA32F;
	case VK_FORMAT_R8_UINT: return G_R8UI;
	case VK_FORMAT_R8G8_UINT: return G_RG8UI;
	case VK_FORMAT_R16_UINT: return G_R16UI;
	case VK_FORMAT_R16_UNORM: return G_R16;
	case VK_FORMAT_R16G16_SINT: return G_RG16I;
	case VK_FORMAT_R16G16_UINT: return G_RG16UI;
	case VK_FORMAT_R16G16_UNORM: return G_RG16;
	case VK_FORMAT_R16G16B16A16_UNORM: return G_RGBA16;
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return G_R11G11B10F;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return G_RGB10A2;
	default: return -1;
	}
}
static VkResult CreateImage(DEV, const VkImageCreateInfo* i, ALLOC, VkImage* out) {
	UNUSED;
	const int f = Format(i->format);
	if (f < 0 || i->imageType != VK_IMAGE_TYPE_2D || !i->mipLevels || i->mipLevels > 15 || i->arrayLayers != 1 || i->samples != 1 || i->extent.depth != 1) {
		char t[120];
		snprintf(t, sizeof t, "an image of format %d, type %d, %u levels, %u layers", i->format, i->imageType, i->mipLevels, i->arrayLayers);
		return No(t);
	}
	NEW(Image, out, VkImage);
	o->format = i->format, o->i.w = i->extent.width, o->i.h = i->extent.height, o->i.format = (uint32_t)f;
	o->i.sw = i->mipLevels == 1 && GpuImageSize(o->i.w, o->i.h, 0, (GpuFormat)f) > 64 * KIB ? GPU_TILED : 0; // small ones in rows: they can be filled by plain copies
	o->size = i->mipLevels == 1 ? GpuImageSize(o->i.w, o->i.h, o->i.sw, (GpuFormat)f) : GpuLevelsSize(o->i.w, o->i.h, i->mipLevels, (GpuFormat)f);
	o->i.levels = i->mipLevels;
	return VK_SUCCESS;
}
static void DestroyImage(DEV, VkImage i, ALLOC) { UNUSED, free(THE(Image, i)); }
static void GetImageMemoryRequirements(DEV, VkImage i, VkMemoryRequirements* r) { (void)d; *r = (VkMemoryRequirements){THE(Image, i)->size, 64 * KIB, 1}; }
static VkResult BindImageMemory(DEV, VkImage i, VkDeviceMemory m, VkDeviceSize at) {
	(void)d;
	Image* o = THE(Image, i);
	o->mem = THE(Mem, m), o->i.bo = &o->mem->bo, o->i.at = at;
	return VK_SUCCESS;
}
static VkResult CreateImageView(DEV, const VkImageViewCreateInfo* i, ALLOC, VkImageView* out) {
	UNUSED;
	const Image* from = THE(Image, i->image);
	if (i->viewType != VK_IMAGE_VIEW_TYPE_2D || i->format != from->format || i->components.r > 0 || i->components.g > 0 || i->components.b > 0 || i->components.a > 0) return No("a view unlike its image");
	NEW(Img, out, VkImageView);
	*o = from->i;
	const VkImageSubresourceRange* const r = &i->subresourceRange;
	const uint32_t levels = from->i.levels ? from->i.levels : 1;
	o->first = r->baseMipLevel, o->last = r->levelCount == VK_REMAINING_MIP_LEVELS ? levels - 1 : r->baseMipLevel + r->levelCount - 1;
	return o->last < levels ? VK_SUCCESS : No("levels an image does not have");
}
static void DestroyImageView(DEV, VkImageView i, ALLOC) { UNUSED, free(THE(Img, i)); }
static VkResult CreateSampler(DEV, const VkSamplerCreateInfo* i, ALLOC, VkSampler* out) {
	UNUSED;
	if (i->magFilter != i->minFilter || i->addressModeU != i->addressModeV || (i->addressModeU != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE && i->addressModeU != VK_SAMPLER_ADDRESS_MODE_REPEAT) || i->anisotropyEnable || i->compareEnable || i->unnormalizedCoordinates) return No("a sampler of this kind");
	uint32_t* o = calloc(4, 4);
	if (!o) return VK_ERROR_OUT_OF_HOST_MEMORY;
	GpuSampler(i->magFilter == VK_FILTER_LINEAR, i->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, o);
	o[2] |= i->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? 2u << 26 : 1u << 26;
	*out = (VkSampler)(uintptr_t)o;
	return VK_SUCCESS;
}
static void DestroySampler(DEV, VkSampler s, ALLOC) { UNUSED, free(THE(uint32_t, s)); }

static VkResult CreateDescriptorSetLayout(DEV, const VkDescriptorSetLayoutCreateInfo* i, ALLOC, VkDescriptorSetLayout* out) {
	UNUSED;
	NEW(Layout, out, VkDescriptorSetLayout);
	for (uint32_t k = 0; k < i->bindingCount; k++) {
		const VkDescriptorSetLayoutBinding* b = &i->pBindings[k];
		const uint32_t slot = Slot(b->binding);
		if (slot >= BINDINGS || b->descriptorCount != 1) {
			char t[120];
			snprintf(t, sizeof t, "binding %u of kind %d, %u of them", b->binding, (int)b->descriptorType, b->descriptorCount);
			return free(o), No(t);
		}
		uint32_t at = o->n++; // in the order of their numbers: dynamic offsets come so
		for (; at && o->b[at - 1].binding > slot; at--) o->b[at] = o->b[at - 1];
		if (at && o->b[at - 1].binding == slot) return free(o), No("two bindings in one place");
		o->b[at] = *b, o->b[at].binding = slot;
		if (b->pImmutableSamplers) memcpy(o->sampler[slot], THE(uint32_t, b->pImmutableSamplers[0]), 16), o->fixed[slot] = true;
	}
	return VK_SUCCESS;
}
static void DestroyDescriptorSetLayout(DEV, VkDescriptorSetLayout l, ALLOC) { UNUSED, free(THE(Layout, l)); }
static VkResult CreatePipelineLayout(DEV, const VkPipelineLayoutCreateInfo* i, ALLOC, VkPipelineLayout* out) {
	UNUSED;
	if (i->setLayoutCount != 1 || i->pushConstantRangeCount) return No("more than one set, or push constants");
	*out = (VkPipelineLayout)(uintptr_t)0x40;
	return VK_SUCCESS;
}
static void DestroyPipelineLayout(DEV, VkPipelineLayout l, ALLOC) { UNUSED, (void)l; }
static VkResult CreateDescriptorPool(DEV, const VkDescriptorPoolCreateInfo* i, ALLOC, VkDescriptorPool* out) {
	UNUSED;
	Pool* o = calloc(1, sizeof *o + i->maxSets * sizeof(Set));
	*out = (VkDescriptorPool)(uintptr_t)o;
	return o ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}
static void DestroyDescriptorPool(DEV, VkDescriptorPool p, ALLOC) { UNUSED, free(THE(Pool, p)); }
static VkResult AllocateDescriptorSets(DEV, const VkDescriptorSetAllocateInfo* i, VkDescriptorSet* out) {
	(void)d;
	Pool* p = THE(Pool, i->descriptorPool);
	for (uint32_t k = 0; k < i->descriptorSetCount; k++) { // no more than the pool was made for: the interface's rule
		Set* s = &p->s[p->n++];
		s->l = THE(Layout, i->pSetLayouts[k]);
		for (uint32_t b = 0; b < BINDINGS; b++)
			if (s->l->fixed[b]) memcpy(s->t + AT(b) / 4, s->l->sampler[b], 16), s->top = s->top > AT(b) + 32 ? s->top : AT(b) + 32;
		out[k] = (VkDescriptorSet)(uintptr_t)s;
	}
	return VK_SUCCESS;
}
static void UpdateDescriptorSets(DEV, uint32_t n, const VkWriteDescriptorSet* w, uint32_t copies, const VkCopyDescriptorSet* c) {
	(void)d, (void)c;
	if (copies) No("copies of descriptors");
	for (; n--; w++) {
		Set* s = THE(Set, w->dstSet);
		const uint32_t b = Slot(w->dstBinding);
		if (b >= BINDINGS || w->descriptorCount != 1 || w->dstArrayElement) { No("a list of descriptors"); continue; }
		uint32_t* t = s->t + AT(b) / 4;
		switch (w->descriptorType) {
		case VK_DESCRIPTOR_TYPE_SAMPLER:
			if (!s->l->fixed[b]) memcpy(t, THE(uint32_t, w->pImageInfo->sampler), 16);
			break;
		case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
		case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: GpuTexture(THE(Img, w->pImageInfo->imageView), t); break;
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
		case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
		case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
			const Buf* f = THE(Buf, w->pBufferInfo->buffer);
			const uint64_t left = f->size - w->pBufferInfo->offset, r = w->pBufferInfo->range == VK_WHOLE_SIZE ? left : w->pBufferInfo->range;
			s->base[b] = f->mem->bo.va + f->at + w->pBufferInfo->offset, s->range[b] = (uint32_t)((r + 3) & ~3ull);
			GpuBuffer(s->base[b], s->range[b], t);
			break;
		}
		default: No("a descriptor of this kind");
		}
		if (s->top < AT(b) + 32) s->top = AT(b) + 32;
	}
}

static VkResult CreateShaderModule(DEV, const VkShaderModuleCreateInfo* i, ALLOC, VkShaderModule* out) {
	UNUSED;
	Module* o = malloc(sizeof *o + i->codeSize);
	*out = (VkShaderModule)(uintptr_t)o;
	if (!o) return VK_ERROR_OUT_OF_HOST_MEMORY;
	o->bytes = i->codeSize, memcpy(o->c, i->pCode, i->codeSize);
	return VK_SUCCESS;
}
static void DestroyShaderModule(DEV, VkShaderModule m, ALLOC) { UNUSED, free(THE(Module, m)); }
static void DestroyPipeline(DEV, VkPipeline p, ALLOC) {
	UNUSED;
	Pipe* o = THE(Pipe, p);
	if (!o) return;
	MemFree(o->code);
	free(o);
}
static VkResult CreateComputePipelines(DEV, VkPipelineCache cache, uint32_t n, const VkComputePipelineCreateInfo* i, ALLOC, VkPipeline* out) {
	(void)cache;
	for (uint32_t k = 0; k < n; k++) out[k] = VK_NULL_HANDLE;
	for (uint32_t k = 0; k < n; k++) {
		bool wave32 = false;
		for (const VkBaseInStructure* b = i[k].stage.pNext; b; b = b->pNext)
			if (b->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) wave32 = ((const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*)b)->requiredSubgroupSize == 32;
		const Module* m = THE(Module, i[k].stage.module);
		if (i[k].stage.pSpecializationInfo && i[k].stage.pSpecializationInfo->mapEntryCount) return No("specialization constants");
		if (strcmp(i[k].stage.pName, "main")) return No("another entry point than main");
		Pipe* o = calloc(1, sizeof *o);
		Bo code;
		if (!o || hv_program(m->c, m->bytes / 4, wave32, &o->p, &code)) return free(o), v.bad = true, VK_ERROR_INITIALIZATION_FAILED;
		pthread_mutex_lock(&v.lock);
		for (Mem* q = v.mem; q; q = q->next) if (q->bo.va == code.va) o->code = q;
		pthread_mutex_unlock(&v.lock);
		out[k] = (VkPipeline)(uintptr_t)o;
	}
	(void)d, (void)a;
	return VK_SUCCESS;
}
static VkResult DeviceWaitIdle(DEV) { (void)d; return VK_SUCCESS; } // whoever records also waits

// ---- commands: straight into the one list (GpuBegin..GpuEnd)
static void CmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint b, VkPipeline p) { (void)c, (void)b, v.pipe = THE(Pipe, p); }
static uint64_t g_table;
static void CmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint bp, VkPipelineLayout l, uint32_t first, uint32_t n, const VkDescriptorSet* sets, uint32_t nd, const uint32_t* dyn) {
	(void)c, (void)bp, (void)l;
	if (first || n != 1) { No("a second set"); return; }
	const Set* s = THE(Set, sets[0]);
	uint32_t t[TABLE / 4], k = 0;
	memcpy(t, s->t, s->top);
	for (uint32_t i = 0; i < s->l->n; i++) {
		const VkDescriptorSetLayoutBinding* b = &s->l->b[i];
		if (b->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && b->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) continue;
		if (k < nd) GpuBuffer(s->base[b->binding] + dyn[k], s->range[b->binding], t + AT(b->binding) / 4);
		k++;
	}
	memcpy(GpuTable(s->top, &g_table), t, s->top);
}
static void CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) {
	(void)c;
	if (!v.pipe || !g_table) { No("a dispatch without a program or its data"); return; }
	pthread_mutex_lock(&v.lock);
	for (const Mem* m = v.mem; m; m = m->next) GpuUse(&m->bo);
	pthread_mutex_unlock(&v.lock);
	GpuDispatch(&v.pipe->p, g_table, x, y, z);
}
static void CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags f, uint32_t n, const VkMemoryBarrier* m, uint32_t nb, const VkBufferMemoryBarrier* bb, uint32_t ni, const VkImageMemoryBarrier* ib) {
	(void)c, (void)a, (void)b, (void)f, (void)n, (void)m, (void)nb, (void)bb, (void)ni, (void)ib;
	GpuBarrier(); // layouts mean nothing here: no compression anywhere
}
static void CmdCopyBuffer(VkCommandBuffer c, VkBuffer from, VkBuffer to, uint32_t n, const VkBufferCopy* r) {
	(void)c;
	const Buf *f = THE(Buf, from), *t = THE(Buf, to);
	GpuUse(&f->mem->bo), GpuUse(&t->mem->bo);
	for (; n--; r++) GpuCopy(f->mem->bo.va + f->at + r->srcOffset, t->mem->bo.va + t->at + r->dstOffset, (uint32_t)r->size);
}
static void CmdCopyBufferToImage(VkCommandBuffer c, VkBuffer from, VkImage to, VkImageLayout l, uint32_t n, const VkBufferImageCopy* r) {
	(void)c, (void)l;
	const Buf* f = THE(Buf, from);
	const Image* t = THE(Image, to);
	if (t->i.sw) { No("filling a large image from a buffer"); return; }
	const uint32_t bpe = GpuBpe((GpuFormat)t->i.format), pitch = (t->i.w * bpe + 255) & ~255u;
	GpuUse(&f->mem->bo), GpuUse(t->i.bo);
	for (; n--; r++)
		for (uint32_t y = 0; y < r->imageExtent.height; y++)
			GpuCopy(f->mem->bo.va + f->at + r->bufferOffset + (uint64_t)y * (r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width) * bpe,
			        t->i.bo->va + t->i.at + (uint64_t)((uint32_t)r->imageOffset.y + y) * pitch + (uint32_t)r->imageOffset.x * bpe, r->imageExtent.width * bpe);
}

static GpuProg kPart = {.c = kPartCode, .bytes = sizeof kPartCode, .rsrc = {PART_RSRC}, .group = {8, 8, 1}};
static void CmdCopyImage(VkCommandBuffer c, VkImage from, VkImageLayout l, VkImage to, VkImageLayout m, uint32_t n, const VkImageCopy* r) {
	(void)c, (void)l, (void)m;
	const Image *f = THE(Image, from), *t = THE(Image, to);
	const uint64_t size = GpuImageSize(f->i.w, f->i.h, f->i.sw, (GpuFormat)f->i.format);
	if (n != 1 || f->i.levels > 1 || t->i.levels > 1 || f->i.format != t->i.format || r->srcOffset.x || r->srcOffset.y || r->dstOffset.x || r->dstOffset.y) { No("a copy of a part, or into another format"); return; }
	if (f->i.sw == t->i.sw && size == GpuImageSize(t->i.w, t->i.h, t->i.sw, (GpuFormat)t->i.format)) { // made alike: what lies beyond the part does no harm
		GpuUse(f->i.bo), GpuUse(t->i.bo);
		GpuCopy(f->i.bo->va + f->i.at, t->i.bo->va + t->i.at, (uint32_t)size);
		return;
	}
	if (f->i.format != G_RGBA8 || GpuProgram(&kPart)) { No("a copy between unlike images"); return; }
	uint64_t        at;
	uint32_t* const d = (uint32_t*)GpuTable(0x200, &at);
	memset(d, 0, 0x200);
	GpuTexture(&f->i, d), GpuSampler(true, true, d + 8), GpuTexture(&t->i, d + 16), GpuBuffer(at + 0x100, 112, d + 24);
	uint32_t* const k = d + 0x100 / 4;
	k[18] = r->extent.width, k[19] = r->extent.height, k[20] = t->i.w, k[21] = t->i.h;
	GpuBarrier();
	GpuDispatch(&kPart, at, (r->extent.width + 7) / 8, (r->extent.height + 7) / 8, 1);
	GpuBarrier();
}
static uint32_t HalfOf(float x) { // of the few values pictures are cleared to
	union { float f; uint32_t u; } k = {x};
	const int e = (int)(k.u >> 23 & 255) - 112;
	return (k.u >> 16 & 0x8000) | (e <= 0 ? 0 : e >= 31 ? 0x7c00 : (uint32_t)e << 10 | (k.u >> 13 & 0x3ff));
}
static void CmdClearColorImage(VkCommandBuffer c, VkImage image, VkImageLayout l, const VkClearColorValue* v0, uint32_t n, const VkImageSubresourceRange* r) {
	(void)c, (void)l, (void)n, (void)r; // all of it: AMD's backend knows no other
	const Image* t = THE(Image, image);
	const float* const f = v0->float32;
	const uint32_t* const u = v0->uint32;
	uint32_t w;
#define N(x, m) ((uint32_t)((x) * (m) + 0.5f))
	switch (t->i.format) {
	case G_R32F: case G_R32UI: w = u[0]; break;
	case G_RG16F: w = HalfOf(f[0]) | HalfOf(f[1]) << 16; break;
	case G_R16F: w = HalfOf(f[0]) * 0x10001u; break;
	case G_RGBA8: w = N(f[0], 255) | N(f[1], 255) << 8 | N(f[2], 255) << 16 | N(f[3], 255) << 24; break;
	case G_R8: w = N(f[0], 255) * 0x01010101u; break;
	case G_RG8: w = (N(f[0], 255) | N(f[1], 255) << 8) * 0x10001u; break;
	case G_R8UI: w = (u[0] & 255) * 0x01010101u; break;
	case G_R16UI: w = (u[0] & 65535) * 0x10001u; break;
	case G_RG16I: case G_RG16UI: w = (u[0] & 65535) | u[1] << 16; break;
	default: w = 0;
		if (u[0] | u[1] | u[2] | u[3]) { No("filling an image of this format"); return; }
	}
#undef N
	GpuUse(t->i.bo);
	GpuFill(t->i.bo->va + t->i.at, w, (uint32_t)(t->size ? t->size : GpuImageSize(t->i.w, t->i.h, t->i.sw, (GpuFormat)t->i.format)));
}
static void CmdFillBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize at, VkDeviceSize n, uint32_t v0) {
	(void)c;
	const Buf* t = THE(Buf, b);
	GpuUse(&t->mem->bo);
	GpuFill(t->mem->bo.va + t->at + at, v0, (uint32_t)(n == VK_WHOLE_SIZE ? t->size - at : n) & ~3u);
}
static VkResult FreeDescriptorSets(DEV, VkDescriptorPool p, uint32_t n, const VkDescriptorSet* s) { (void)d, (void)p, (void)n, (void)s; return VK_SUCCESS; } // with their pool
static VkResult FlushMappedMemoryRanges(DEV, uint32_t n, const VkMappedMemoryRange* r) { (void)d, (void)n, (void)r; return VK_SUCCESS; }
static void UnmapMemory(DEV, VkDeviceMemory m) { (void)d, (void)m; }
static void GetPhysicalDeviceProperties(VkPhysicalDevice p, VkPhysicalDeviceProperties* o) {
	VkPhysicalDeviceProperties2 q = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	GetPhysicalDeviceProperties2(p, &q);
	*o = q.properties;
}
static void GetPhysicalDeviceFeatures(VkPhysicalDevice p, VkPhysicalDeviceFeatures* o) {
	VkPhysicalDeviceFeatures2 q = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	GetPhysicalDeviceFeatures2(p, &q);
	*o = q.features;
}
static void GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice p, uint32_t* n, VkQueueFamilyProperties* o) {
	(void)p;
	if (o && *n) o[0] = (VkQueueFamilyProperties){VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 1, 64, {1, 1, 1}};
	*n = 1;
}
static VkResult EnumerateDeviceExtensionProperties(VkPhysicalDevice p, const char* layer, uint32_t* n, VkExtensionProperties* o) {
	static const char* const k[] = {"VK_KHR_shader_float16_int8", "VK_EXT_subgroup_size_control", "VK_KHR_shader_integer_dot_product"};
	(void)p, (void)layer;
	const uint32_t all = sizeof k / sizeof *k, m = o && *n < all ? *n : all;
	for (uint32_t i = 0; o && i < m; i++) memset(&o[i], 0, sizeof *o), snprintf(o[i].extensionName, sizeof o[i].extensionName, "%s", k[i]), o[i].specVersion = 1;
	*n = m;
	return m < all ? VK_INCOMPLETE : VK_SUCCESS;
}
static VkResult Refused(void) { return No("a function that is not here"); }

static void* Find(const char* n) {
	static const struct { const char* n; void* f; } k[] = {
#define X(f) {"vk" #f, (void*)f},
		X(AllocateDescriptorSets) X(AllocateMemory) X(BindBufferMemory) X(BindImageMemory) X(CmdBindDescriptorSets) X(CmdBindPipeline) X(CmdCopyBuffer) X(CmdCopyBufferToImage) X(CmdDispatch) X(CmdPipelineBarrier)
		X(CreateBuffer) X(CreateComputePipelines) X(CreateDescriptorPool) X(CreateDescriptorSetLayout) X(CreateImage) X(CreateImageView) X(CreatePipelineLayout) X(CreateSampler) X(CreateShaderModule)
		X(DestroyBuffer) X(DestroyDescriptorPool) X(DestroyDescriptorSetLayout) X(DestroyImage) X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout) X(DestroySampler) X(DestroyShaderModule)
		X(DeviceWaitIdle) X(FreeMemory) X(GetBufferMemoryRequirements) X(GetImageMemoryRequirements) X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceProperties2) X(MapMemory) X(UpdateDescriptorSets)
		X(CmdCopyImage) X(CmdClearColorImage) X(CmdFillBuffer) X(FreeDescriptorSets) X(FlushMappedMemoryRanges) X(UnmapMemory) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceFeatures)
		X(GetPhysicalDeviceQueueFamilyProperties) X(EnumerateDeviceExtensionProperties)
#undef X
	};
	for (size_t i = 0; i < sizeof k / sizeof *k; i++) if (!strcmp(k[i].n, n)) return k[i].f;
	return NULL;
}
void* hv_proc(const char* n) {
	void* const f = Find(n);
	if (!f) fprintf(stderr, "[helix] asked for %s, which is not here\n", n);
	return f;
}
void* hv_import(const char* n) {
	void* const f = Find(n);
	return f ? f : (void*)Refused;
}
VkImage hv_wrap(const Img* image, VkFormat format) {
	Image* o = calloc(1, sizeof *o);
	if (o) o->i = *image, o->format = format, o->ours = true;
	return (VkImage)(uintptr_t)o;
}
void hv_unwrap(VkImage i) { free(THE(Image, i)); }
bool hv_failed(void) { return v.bad; }
int hv_open(const char* server, const char* lib) {
	snprintf(v.server, sizeof v.server, "%s", server), snprintf(v.lib, sizeof v.lib, "%s", lib);
	if (!v.users++) v.bad = false, v.pipe = NULL, g_table = 0;
	return ServerStart();
}
void hv_close(void) {
	if (!v.users || --v.users) return; // the other one still draws: what this one left goes with it
	ServerEnd();
	while (v.mem) MemFree(v.mem);
	v.pipe = NULL, g_table = 0;
}
