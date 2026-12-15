// Installer owns the incoming component. Applications is outside that component.
#import <Foundation/Foundation.h>
#import <Security/Security.h>
#include <fcntl.h>
#include <libproc.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

static int refuse(const char *reason) {
    fprintf(stderr, "Hands: %s\n", reason);
    return 1;
}

static BOOL identified(NSString *path, NSString *policy, BOOL incoming) {
    NSURL *url = [NSURL fileURLWithPath:path];
    SecStaticCodeRef code = NULL;
    SecRequirementRef requirement = NULL;
    OSStatus result = SecRequirementCreateWithString((__bridge CFStringRef)policy, kSecCSDefaultFlags, &requirement);
    if (result == errSecSuccess)
        result = SecStaticCodeCreateWithPath((__bridge CFURLRef)url, kSecCSDefaultFlags, &code);
    if (result == errSecSuccess) {
        // A missing runtime is repairable. The executable must still identify its publisher.
        SecCSFlags flags = incoming ? kSecCSStrictValidate | kSecCSCheckNestedCode : kSecCSDoNotValidateResources;
        result = SecStaticCodeCheckValidity(code, flags, requirement);
    }
    if (code) CFRelease(code);
    if (requirement) CFRelease(requirement);
    return result == errSecSuccess;
}

static int installed(NSString *app, NSString *policy, NSString *format, BOOL *present) {
    struct stat info;
    if (lstat(app.fileSystemRepresentation, &info) != 0) {
        if (errno == ENOENT) { *present = NO; return 0; }
        return refuse("Check access to Applications and reopen Hands.pkg.");
    }
    *present = YES;
    if (!S_ISDIR(info.st_mode) || !identified(app, policy, NO))
        return refuse("Move the other Hands.app out of Applications and keep it as a backup. Reopen Hands.pkg.");
    NSString *metadata = [app stringByAppendingPathComponent:@"Contents/Info.plist"];
    NSDictionary *settings = [NSDictionary dictionaryWithContentsOfFile:metadata];
    if (![(settings[@"HandsDataFormat"] ?: @"1") isEqual:format])
        return refuse("This version cannot use the installed app’s data. Keep your app and use a compatible Hands.pkg.");

    // [LAW:no-ambient-temporal-coupling] The launcher holds the shared side until process exit.
    // Retain this descriptor through the rename. Check executable use for releases predating that lock.
    NSString *binary = [app stringByAppendingPathComponent:@"Contents/MacOS/Hands"];
    pid_t user;
    if (open(metadata.fileSystemRepresentation, O_RDONLY | O_EXLOCK | O_NONBLOCK | O_CLOEXEC) < 0 ||
        proc_listpidspath(PROC_ALL_PIDS, 0, binary.fileSystemRepresentation,
                          PROC_LISTPIDSPATH_EXCLUDE_EVTONLY, &user, sizeof(user)) != 0)
        return refuse("Finish your draft, choose Quit Hands from the hand and reopen Hands.pkg. Leave project terminals open.");
    return 0;
}

static int change(NSString *from, NSString *to, BOOL exchange) {
    if (renamex_np(from.fileSystemRepresentation, to.fileSystemRepresentation, exchange ? RENAME_SWAP : RENAME_EXCL)) {
        perror("Hands could not switch applications");
        return 1;
    }
    return 0;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 6) return refuse("Use Hands.pkg to install Hands.");
        NSString *step = @(argv[1]), *live = @(argv[2]), *incoming = @(argv[3]);
        NSString *policy = @(argv[4]), *format = @(argv[5]);
        BOOL exists = NO;
        if (installed(live, policy, format, &exists)) return 1;
        if ([step isEqual:@"check"]) return 0;
        if ([step isEqual:@"restore"]) {
            if (!exists || !identified(incoming, policy, NO)) return refuse("Reopen the previous Hands.pkg.");
            return change(incoming, live, YES);
        }
        if (![step isEqual:@"install"] || !identified(incoming, policy, YES))
            return refuse("The new app is incomplete. Download Hands.pkg again.");
        // After the atomic switch, the old version occupies Installer's staging slot.
        // The next install replaces only that slot, even after an interruption.
        return change(incoming, live, exists);
    }
}
