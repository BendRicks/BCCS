// SPDX-License-Identifier: GPL-2.0-or-later
//
// kyty_test LIB OUT.ppm FRAMES INW INH OUTW OUTH
// Calls the library Kyty opens for "FSR" (kyty_helix.c) the way Kyty's fsr.cpp does: its device features, images in
// GENERAL, its descriptors, half-float colour, R32 depth, RG16F motion. The scene is a moving pattern whose true
// picture is known, so the result is a number: PSNR against it, beside plain linear scaling of the same frame.
// KT_SIGN=-1 turns the jitter's sign (must come out worse), KT_D32=1 gives depth as a depth format,
// KT_DYN=1 renders the last half of the frames at 3/4 size into the same images (dynamic resolution).
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define __declspec(x)
#include "ffx/ffx_upscale.h"

#define V(x) do { const VkResult r_ = (x); if (r_) { fprintf(stderr, "%s: %d\n", #x, r_); exit(1); } } while (0)
static VkDevice d; static VkPhysicalDevice pd; static VkQueue q;

static uint32_t Mem(uint32_t bits, VkMemoryPropertyFlags f) {
	VkPhysicalDeviceMemoryProperties p; vkGetPhysicalDeviceMemoryProperties(pd, &p);
	for (uint32_t i = 0; i < p.memoryTypeCount; i++) if (bits >> i & 1 && (p.memoryTypes[i].propertyFlags & f) == f) return i;
	fprintf(stderr, "no memory type\n"); exit(1);
}
static VkBuffer Buf(size_t n, VkBufferUsageFlags u, void** map) {
	VkBuffer b; VkDeviceMemory m; VkMemoryRequirements r;
	V(vkCreateBuffer(d, &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = u}, NULL, &b));
	vkGetBufferMemoryRequirements(d, b, &r);
	V(vkAllocateMemory(d, &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = Mem(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)}, NULL, &m));
	V(vkBindBufferMemory(d, b, m, 0)); V(vkMapMemory(d, m, 0, VK_WHOLE_SIZE, 0, map)); return b;
}
static VkImage Img(VkFormat f, uint32_t w, uint32_t h, VkImageUsageFlags u) {
	VkImage i; VkDeviceMemory m; VkMemoryRequirements r;
	V(vkCreateImage(d, &(VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1, .usage = u | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &i));
	vkGetImageMemoryRequirements(d, i, &r);
	V(vkAllocateMemory(d, &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = Mem(r.memoryTypeBits, 0)}, NULL, &m));
	V(vkBindImageMemory(d, i, m, 0)); return i;
}
static uint16_t Half(float f) {
	union { float f; uint32_t u; } v = {f};
	const uint32_t s = v.u >> 16 & 0x8000; const int e = (int)(v.u >> 23 & 255) - 112;
	return e <= 0 ? (uint16_t)s : e > 30 ? (uint16_t)(s | 0x7bff) : (uint16_t)(s | (uint32_t)e << 10 | (v.u >> 13 & 1023));
}
static float Float(uint16_t h) {
	const int e = h >> 10 & 31, m = h & 1023; const float s = h & 0x8000 ? -1 : 1;
	return e == 31 ? NAN : e ? s * ldexpf(1.0f + (float)m / 1024, e - 15) : s * ldexpf((float)m / 1024, -14);
}

// The scene in output pixels: thin slanted lines, rings, a grid and flat colour, sliding by kVel each frame.
static const float kVel[2] = {2.6f, 1.4f};
static void Scene(float x, float y, float* c) {
	const int cell = ((int)floorf(x / 160) + 7 * (int)floorf(y / 160)) & 3;
	const float u = x - 160 * floorf(x / 160) - 80, v = y - 160 * floorf(y / 160) - 80;
	float k;
	if (cell == 0) k = fmodf(fabsf(u * 0.97f + v * 0.26f) , 12) < 3 ? 1 : 0.1f;
	else if (cell == 1) k = fmodf(sqrtf(u * u + v * v), 14) < 4 ? 0.9f : 0.2f;
	else if (cell == 2) k = fmodf(u + 80, 20) < 2 || fmodf(v + 80, 20) < 2 ? 0.95f : 0.3f;
	else k = 0.25f + 0.5f * (u + v + 160) / 320;
	c[0] = k, c[1] = k * (cell & 1 ? 0.6f : 0.9f), c[2] = k * (cell & 2 ? 0.5f : 0.95f);
}
static float Halton(int i, int b) { float f = 1, r = 0; for (; i; i /= b) f /= (float)b, r += f * (float)(i % b); return r; }
static double Now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec / 1e9; }

static struct FfxApiResource Res(VkImage i, uint32_t f, uint32_t w, uint32_t h, uint32_t usage) {
	struct FfxApiResource r = {.resource = (void*)i, .state = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS};
	r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D, r.description.format = f, r.description.width = w, r.description.height = h;
	r.description.depth = 1, r.description.mipCount = 1, r.description.usage = usage;
	return r;
}

int main(int c, char** a) {
	if (c < 8) { fprintf(stderr, "see the head of kyty_test.c\n"); return 2; }
	const uint32_t frames = (uint32_t)atoi(a[3]), iw = (uint32_t)atoi(a[4]), ih = (uint32_t)atoi(a[5]), ow = (uint32_t)atoi(a[6]), oh = (uint32_t)atoi(a[7]);
	const float sign = getenv("KT_SIGN") ? (float)atof(getenv("KT_SIGN")) : 1;
	const int d32 = getenv("KT_D32") != NULL, dyn = getenv("KT_DYN") != NULL;
	void* lib = dlopen(a[1], RTLD_NOW);
	if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 1; }
	PfnFfxCreateContext create = (PfnFfxCreateContext)dlsym(lib, "ffxCreateContext"); PfnFfxDestroyContext destroy = (PfnFfxDestroyContext)dlsym(lib, "ffxDestroyContext");
	PfnFfxQuery query = (PfnFfxQuery)dlsym(lib, "ffxQuery"); PfnFfxDispatch dispatch = (PfnFfxDispatch)dlsym(lib, "ffxDispatch");
	if (!create || !destroy || !query || !dispatch) { fprintf(stderr, "an entry point is missing\n"); return 1; }

	VkInstance in;
	V(vkCreateInstance(&(VkInstanceCreateInfo){.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}}, NULL, &in));
	uint32_t n = 1; vkEnumeratePhysicalDevices(in, &n, &pd);
	VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
	VkPhysicalDeviceVulkan13Features s13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	VkPhysicalDeviceVulkan12Features s12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &s13};
	VkPhysicalDeviceFeatures2 s2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s12};
	vkGetPhysicalDeviceFeatures2(pd, &s2);
	// Only what Kyty turns on (vulkanWindow.cpp), as far as compute can see it.
	VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .synchronization2 = 1, .dynamicRendering = 1, .robustImageAccess = s13.robustImageAccess,
		.subgroupSizeControl = s13.subgroupSizeControl, .shaderIntegerDotProduct = s13.shaderIntegerDotProduct, .computeFullSubgroups = s13.computeFullSubgroups};
	VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .samplerMirrorClampToEdge = 1, .storageBuffer8BitAccess = 1, .shaderBufferInt64Atomics = 1,
		.shaderSampledImageArrayNonUniformIndexing = 1, .shaderStorageBufferArrayNonUniformIndexing = 1, .shaderStorageImageArrayNonUniformIndexing = 1, .descriptorBindingSampledImageUpdateAfterBind = 1,
		.descriptorBindingUpdateUnusedWhilePending = 1, .descriptorBindingPartiallyBound = 1, .timelineSemaphore = 1, .bufferDeviceAddress = 1, .shaderOutputViewportIndex = 1, .shaderOutputLayer = 1,
		.shaderSharedInt64Atomics = s12.shaderSharedInt64Atomics, .samplerFilterMinmax = s12.samplerFilterMinmax, .shaderFloat16 = s12.shaderFloat16, .shaderInt8 = s12.shaderInt8, .separateDepthStencilLayouts = s12.separateDepthStencilLayouts};
	VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = 1, .shaderDrawParameters = 1};
	const VkPhysicalDeviceFeatures f = {.robustBufferAccess = 1, .samplerAnisotropy = 1, .fragmentStoresAndAtomics = 1, .vertexPipelineStoresAndAtomics = 1, .shaderStorageImageWriteWithoutFormat = 1,
		.shaderImageGatherExtended = 1, .shaderResourceMinLod = 1, .shaderInt64 = 1, .shaderFloat64 = s2.features.shaderFloat64, .shaderInt16 = s2.features.shaderInt16};
	const float one = 1;
	const char* ext[] = {"VK_KHR_push_descriptor", "VK_EXT_robustness2"};
	V(vkCreateDevice(pd, &(VkDeviceCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11, .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &one}, .enabledExtensionCount = 2, .ppEnabledExtensionNames = ext, .pEnabledFeatures = &f}, NULL, &d));
	vkGetDeviceQueue(d, 0, 0, &q);

	// As Fsr::Init: the versions query is given the backend's three handles, not the device.
	struct { ffxCreateContextDescHeader header; struct { VkDevice d; VkPhysicalDevice p; PFN_vkGetDeviceProcAddr g; } h; } be = {{0x3u, NULL}, {d, pd, vkGetDeviceProcAddr}};
	uint64_t count = 1; const char* name = NULL;
	struct ffxQueryDescGetVersions qv = {{FFX_API_QUERY_DESC_TYPE_GET_VERSIONS, NULL}, FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &be.h, &count, NULL, &name};
	ffxReturnCode_t rc = query(NULL, &qv.header);
	printf("%s: query %u, %llu versions, first \"%s\"\n", pp.deviceName, rc, (unsigned long long)count, name ? name : "");
	if (rc || !count || !name) return 1;

	// As Fsr::CreateContext; twice, for a game changes its sizes on the way.
	struct { ffxCreateContextDescHeader header; uint32_t version; } ver = {{0x0001000bu, &be.header}, 4u << 22 | 1u << 12 | 2u};
	struct ffxCreateContextDescUpscale cd = {.header = {FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &ver.header},
		.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION | FFX_UPSCALE_ENABLE_DEPTH_INVERTED | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE, .maxRenderSize = {iw / 2, ih / 2}, .maxUpscaleSize = {ow / 2, oh / 2}};
	ffxContext ctx = NULL;
	if ((rc = create(&ctx, &cd.header, NULL))) { printf("create (half size) %u\n", rc); return 1; }
	printf("destroy %u\n", destroy(&ctx, NULL));
	cd.maxRenderSize = (struct FfxApiDimensions2D){iw, ih}, cd.maxUpscaleSize = (struct FfxApiDimensions2D){ow, oh}, ctx = NULL;
	const double t0 = Now();
	if ((rc = create(&ctx, &cd.header, NULL))) { printf("create %u\n", rc); return 1; }
	printf("context in %.2f s\n", Now() - t0);

	const VkImage col = Img(VK_FORMAT_R16G16B16A16_SFLOAT, iw, ih, VK_IMAGE_USAGE_STORAGE_BIT), mot = Img(VK_FORMAT_R16G16_SFLOAT, iw, ih, VK_IMAGE_USAGE_STORAGE_BIT);
	const VkImage dep = d32 ? Img(VK_FORMAT_D32_SFLOAT, iw, ih, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) : Img(VK_FORMAT_R32_SFLOAT, iw, ih, VK_IMAGE_USAGE_STORAGE_BIT);
	const VkImage out = Img(VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh, VK_IMAGE_USAGE_STORAGE_BIT), all[4] = {col, mot, dep, out};
	uint8_t *sm; uint16_t* om;
	const size_t px = (size_t)iw * ih;
	const VkBuffer sb = Buf(px * 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, (void**)&sm), ob = Buf((size_t)ow * oh * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, (void**)&om);
	VkCommandPool cp; VkCommandBuffer cb; VkFence fe; VkQueryPool qp;
	V(vkCreateCommandPool(d, &(VkCommandPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &cp));
	V(vkAllocateCommandBuffers(d, &(VkCommandBufferAllocateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .commandBufferCount = 1}, &cb));
	V(vkCreateFence(d, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fe));
	V(vkCreateQueryPool(d, &(VkQueryPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2}, NULL, &qp));
	double sum = 0; uint32_t cnt = 0, rw = iw, rh = ih;
	for (uint32_t i = 0; i < frames; i++) {
		if (dyn && i >= frames / 2) rw = iw * 3 / 4, rh = ih * 3 / 4;
		const float jx = Halton((int)(i % 32) + 1, 2) - 0.5f, jy = Halton((int)(i % 32) + 1, 3) - 0.5f;
		const float sx = (float)ow / (float)rw, sy = (float)oh / (float)rh;
#pragma omp parallel for
		for (uint32_t y = 0; y < ih; y++) for (uint32_t x = 0; x < iw; x++) {
			const size_t k = (size_t)y * iw + x;
			float rgb[3] = {0};
			if (x < rw && y < rh) Scene(((float)x + 0.5f - jx) * sx - kVel[0] * (float)i, ((float)y + 0.5f - jy) * sy - kVel[1] * (float)i, rgb);
			uint16_t* p = (uint16_t*)(void*)sm + 4 * k; p[0] = Half(rgb[0]), p[1] = Half(rgb[1]), p[2] = Half(rgb[2]), p[3] = Half(1);
			uint16_t* m = (uint16_t*)(void*)(sm + px * 8) + 2 * k; m[0] = Half(-kVel[0] / (float)ow), m[1] = Half(-kVel[1] / (float)oh); // to the last frame, in screens
			((float*)(void*)(sm + px * 12))[k] = 0.1f;
		}
		V(vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
		vkCmdResetQueryPool(cb, qp, 0, 2);
		VkImageMemoryBarrier b[4];
		for (int k = 0; k < 4; k++) b[k] = (VkImageMemoryBarrier){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
			.oldLayout = i ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL, .image = all[k], .subresourceRange = {k == 2 && d32 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 4, b);
		const VkDeviceSize off[3] = {0, px * 8, px * 12};
		for (int k = 0; k < 3; k++) vkCmdCopyBufferToImage(cb, sb, all[k], VK_IMAGE_LAYOUT_GENERAL, 1, &(VkBufferImageCopy){.bufferOffset = off[k], .imageSubresource = {b[k].subresourceRange.aspectMask, 0, 0, 1}, .imageExtent = {iw, ih, 1}});
		for (int k = 0; k < 4; k++) b[k].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 4, b);
		vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 0);
		// As Fsr::SetDispatch.
		struct ffxDispatchDescUpscale u = {.header = {FFX_API_DISPATCH_DESC_TYPE_UPSCALE, NULL}, .commandList = cb,
			.color = Res(col, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, iw, ih, 0), .depth = Res(dep, FFX_API_SURFACE_FORMAT_R32_FLOAT, iw, ih, d32 ? FFX_API_RESOURCE_USAGE_DEPTHTARGET : 0),
			.motionVectors = Res(mot, FFX_API_SURFACE_FORMAT_R16G16_FLOAT, iw, ih, 0), .output = Res(out, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, ow, oh, FFX_API_RESOURCE_USAGE_UAV),
			.jitterOffset = {sign * jx, sign * jy}, .motionVectorScale = {(float)rw, (float)rh}, .renderSize = {rw, rh}, .upscaleSize = {ow, oh}, .frameTimeDelta = 1000.0f / 60, .preExposure = 1, .reset = i == 0,
			.cameraNear = 0.1f, .cameraFar = 1000, .cameraFovAngleVertical = 1, .viewSpaceToMetersFactor = 1};
		if ((rc = dispatch(&ctx, &u.header))) { printf("frame %u: dispatch %u\n", i, rc); return 1; }
		vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, 1);
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 4, b);
		if (i + 1 == frames) vkCmdCopyImageToBuffer(cb, out, VK_IMAGE_LAYOUT_GENERAL, ob, 1, &(VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {ow, oh, 1}});
		V(vkEndCommandBuffer(cb));
		V(vkQueueSubmit(q, 1, &(VkSubmitInfo){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}, fe));
		const VkResult w = vkWaitForFences(d, 1, &fe, 1, 5000000000ull);
		if (w) { printf("frame %u: wait %d\n", i, w); return 1; }
		V(vkResetFences(d, 1, &fe));
		uint64_t ts[2]; V(vkGetQueryPoolResults(d, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
		if (i >= 4) sum += (double)(ts[1] - ts[0]) * pp.limits.timestampPeriod / 1e6, cnt++;
	}
	printf("GPU %.2f ms a frame\n", cnt ? sum / cnt : 0);

	// Against the true picture (16 samples a pixel), and the same for linear scaling of the last frame.
	double e1 = 0, e2 = 0; uint64_t bad = 0;
	const uint16_t* src = (const uint16_t*)(const void*)sm;
	const uint32_t last = frames - 1;
	uint8_t* pic = malloc((size_t)ow * oh * 3);
#pragma omp parallel for reduction(+ : e1, e2, bad)
	for (uint32_t y = 0; y < oh; y++) for (uint32_t x = 0; x < ow; x++) {
		float t[3] = {0};
		for (int k = 0; k < 16; k++) { float s[3]; Scene((float)x + ((float)(k & 3) + 0.5f) / 4 - kVel[0] * (float)last, (float)y + ((float)(k >> 2) + 0.5f) / 4 - kVel[1] * (float)last, s); for (int j = 0; j < 3; j++) t[j] += s[j] / 16; }
		float lx = ((float)x + 0.5f) * (float)rw / (float)ow - 0.5f, ly = ((float)y + 0.5f) * (float)rh / (float)oh - 0.5f;
		lx = fminf(fmaxf(lx, 0), (float)rw - 1.001f), ly = fminf(fmaxf(ly, 0), (float)rh - 1.001f);
		const uint32_t x0 = (uint32_t)lx, y0 = (uint32_t)ly; const float fx = lx - (float)x0, fy = ly - (float)y0;
		for (int j = 0; j < 3; j++) {
			const float g = Float(om[4 * ((size_t)y * ow + x) + (size_t)j]);
#define P(X, Y) Float(src[4 * ((size_t)(Y) * iw + (X)) + (size_t)j])
			const float l = (P(x0, y0) * (1 - fx) + P(x0 + 1, y0) * fx) * (1 - fy) + (P(x0, y0 + 1) * (1 - fx) + P(x0 + 1, y0 + 1) * fx) * fy;
			if (!isfinite(g)) bad++; else e1 += (double)(g - t[j]) * (g - t[j]);
			e2 += (double)(l - t[j]) * (l - t[j]);
			pic[3 * ((size_t)y * ow + x) + (size_t)j] = (uint8_t)(255 * fminf(fmaxf(isfinite(g) ? g : 0, 0), 1));
		}
	}
	const double np = 3.0 * ow * oh;
	printf("PSNR %.2f dB, linear scaling %.2f dB, %llu values not finite\n", -10 * log10(e1 / np), -10 * log10(e2 / np), (unsigned long long)bad);
	FILE* o = fopen(a[2], "wb"); fprintf(o, "P6\n%u %u\n255\n", ow, oh); fwrite(pic, 3, (size_t)ow * oh, o); fclose(o);
	printf("destroy %u\n", destroy(&ctx, NULL));
	vkDestroyDevice(d, NULL);
	return 0;
}
