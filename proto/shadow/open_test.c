// open_test LIBRARY: loads the library with every symbol bound, as the game does; prints "open 0" or what is missing.
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char** argv) {
	void* h = argc > 1 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
	const char* e = h ? NULL : dlerror();
	printf("open %d%s%s\n", h ? 0 : 1, e ? " " : "", e ? e : "");
	return h ? 0 : 1;
}
