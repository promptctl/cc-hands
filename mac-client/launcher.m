#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <Security/Security.h>
#include <dlfcn.h>
#include <stdio.h>

// These functions are called in-process by the Python application via ctypes.
static NSMutableDictionary *pairingQuery(void) {
    return [@{(__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
              (__bridge id)kSecAttrService: [NSBundle mainBundle].bundleIdentifier,
              (__bridge id)kSecAttrAccount: @"paired-hub"} mutableCopy];
}

int HandsSavePairing(const char *value) {
    NSMutableDictionary *query = pairingQuery();
    NSData *data = [NSData dataWithBytes:value length:strlen(value)];
    NSDictionary *changes = @{(__bridge id)kSecValueData: data};
    OSStatus status = SecItemUpdate((__bridge CFDictionaryRef)query, (__bridge CFDictionaryRef)changes);
    if (status != errSecItemNotFound) return status;
    [query addEntriesFromDictionary:changes];
    query[(__bridge id)kSecAttrAccessible] = (__bridge id)kSecAttrAccessibleWhenUnlockedThisDeviceOnly;
    return SecItemAdd((__bridge CFDictionaryRef)query, NULL);
}

int HandsReadPairing(char *buffer, size_t capacity) {
    NSMutableDictionary *query = pairingQuery();
    query[(__bridge id)kSecReturnData] = @YES;
    CFTypeRef found = NULL;
    OSStatus status = SecItemCopyMatching((__bridge CFDictionaryRef)query, &found);
    if (status != errSecSuccess) return status;
    NSData *data = CFBridgingRelease(found);
    if (data.length >= capacity) return errSecBufferTooSmall;
    memcpy(buffer, data.bytes, data.length);
    buffer[data.length] = 0;
    return 0;
}

int HandsMicStatus(void) {
    return (int)[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
}

void HandsAskMic(void) {
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {}];
}

// Run the installed Python environment in this bundle's process. Launch Services
// and the microphone privacy prompt can then identify the application using it.
int main(int argc, char **argv) {
    @autoreleasepool {
        NSURL *url = [[NSBundle mainBundle] URLForResource:@"runtime" withExtension:@"plist"];
        NSDictionary *runtime = url ? [NSDictionary dictionaryWithContentsOfURL:url] : nil;
        NSString *python = runtime[@"executable"];
        NSString *library = runtime[@"library"];
        if (![python isKindOfClass:[NSString class]] || ![library isKindOfClass:[NSString class]]) {
            fputs("Hands Client has no installed runtime. Run hands install-client again.\n", stderr);
            return 1;
        }
        void *handle = dlopen(library.fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL);
        int (*python_main)(int, char **) = handle ? dlsym(handle, "Py_BytesMain") : NULL;
        if (!python_main) {
            fprintf(stderr, "Cannot load the installed Hands Python runtime: %s\n", dlerror());
            return 1;
        }
        char **args = calloc((size_t)argc + 4, sizeof(char *));
        if (!args) return 1;
        args[0] = (char *)python.fileSystemRepresentation;
        args[1] = "-I";
        args[2] = "-m";
        args[3] = "hands.client.app";
        for (int i = 1; i < argc; ++i) args[i + 3] = argv[i];
        int status = python_main(argc + 3, args);
        free(args);
        return status;
    }
}
