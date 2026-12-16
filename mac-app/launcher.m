// Finder and the installed CLI share one interpreter and resolve it from this application.
#import <AppKit/AppKit.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

int HandsOpenInstalled(void);

static BOOL alerted = NO;

void HandsMessage(const char *title, const char *detail) {
    alerted = YES;
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    NSAlert *alert = [[NSAlert alloc] init];
    alert.messageText = [NSString stringWithUTF8String:title];
    alert.informativeText = [NSString stringWithUTF8String:detail];
    [alert addButtonWithTitle:@"Close"];
    [NSApp activateIgnoringOtherApps:YES];
    [alert runModal];
}

static int failed(BOOL gui, NSString *detail) {
    fprintf(stderr, "Hands: %s\n", detail.UTF8String);
    if (gui) HandsMessage("Hands couldn’t open", detail.UTF8String);
    return 1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        BOOL gui = argc == 1 || (argc == 3 && !strcmp(argv[1], "--settings"));
        if (argc == 3 && !strcmp(argv[1], "--check-install")) alarm(45);
        NSBundle *bundle = [NSBundle mainBundle];
        // The hand and its voice service each hold their own descriptor until exit.
        // A settings restart takes a new one. Nothing in a project terminal inherits it.
        NSString *metadata = [bundle.bundlePath stringByAppendingPathComponent:@"Contents/Info.plist"];
        if (open(metadata.fileSystemRepresentation, O_RDONLY | O_SHLOCK | O_NONBLOCK | O_CLOEXEC) < 0)
            return failed(gui, @"Hands is being replaced or its version information is missing. Finish installation and reopen Hands.");
        if (argc == 2 && !strcmp(argv[1], "--open-install")) return HandsOpenInstalled();
        NSString *minimum = [bundle objectForInfoDictionaryKey:@"LSMinimumSystemVersion"];
        NSString *current = [[NSProcessInfo processInfo] operatingSystemVersionString];
        NSArray<NSString *> *parts = [minimum componentsSeparatedByString:@"."];
        if (parts.count < 2) return failed(gui, @"Reinstall Hands.pkg to restore the app’s version information.");
        NSOperatingSystemVersion required = {parts[0].integerValue, parts[1].integerValue,
                                             parts.count > 2 ? parts[2].integerValue : 0};
        if (![[NSProcessInfo processInfo] isOperatingSystemAtLeastVersion:required])
            return failed(gui, [NSString stringWithFormat:@"Hands needs macOS %@ or later. This Mac runs %@.", minimum, current]);

        // [LAW:one-source-of-truth] Python uses the bundled executable for its prefix and all child processes.
        NSString *runtime = [bundle.resourcePath stringByAppendingPathComponent:@"runtime"];
        NSString *python = [runtime stringByAppendingPathComponent:@"bin/python3.12"];
        NSString *library = [runtime stringByAppendingPathComponent:@"lib/libpython3.12.dylib"];
        if (![[NSFileManager defaultManager] isExecutableFileAtPath:python])
            return failed(gui, @"The Python interpreter is missing. Open Hands.pkg to repair Hands.");
        // CPython's macOS getpath reads executable overrides even before isolated site initialization.
        unsetenv("__PYVENV_LAUNCHER__");
        unsetenv("PYTHONEXECUTABLE");
        void *handle = dlopen(library.fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL);
        int (*run)(int, char **) = handle ? dlsym(handle, "Py_BytesMain") : NULL;
        if (!run) return failed(gui, [NSString stringWithFormat:@"Open Hands.pkg to repair the runtime. %s", dlerror()]);
        char **args = calloc((size_t)argc + 5, sizeof(char *));
        if (!args) return failed(gui, @"Free some memory and reopen Hands.");
        args[0] = (char *)python.fileSystemRepresentation;
        args[1] = "-I";
        args[2] = "-B";
        args[3] = "-m";
        args[4] = "hands.daemon.desktop";
        for (int i = 1; i < argc; ++i) args[i + 4] = argv[i];
        int status = run(argc + 4, args);
        free(args);
        if (gui && status && !alerted) return failed(YES, @"Local setup could not start. Reopen Hands.pkg to repair the application.");
        return status;
    }
}
