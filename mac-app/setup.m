// The main thread owns AppKit. One worker checks the installation at a time.
#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#include <stdatomic.h>
#include <notify.h>
#include <poll.h>
#include <sys/event.h>

static const int setupTimeoutMS = 45000;

// [LAW:no-ambient-temporal-coupling] The setup process holds the version lock.
// Restore only after that instance exits. A late window must not start a voice child.
static NSString *acceptance(NSString *receipt) {
    return [receipt stringByAppendingString:@".accepted"];
}

// install-policy.sh may restore after an exited launch. A still-live or unobserved
// instance needs a distinct result, even if the request to terminate succeeded.
typedef NS_ENUM(int, LaunchResult) { SetupAccepted, SetupExited, SetupBusy = 75 };

static int nextEvent(int queue, uint64_t deadline) {
    struct kevent event;
    for (;;) {
        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        if (now >= deadline) return 0;
        uint64_t left = deadline - now;
        struct timespec remaining = {left / NSEC_PER_SEC, left % NSEC_PER_SEC};
        int count = kevent(queue, NULL, 0, &event, 1, &remaining);
        if (count < 0 && errno == EINTR) continue;
        return count == 1 ? event.filter : 0;
    }
}

static LaunchResult presented(int queue, pid_t pid, NSString *receipt, int descriptor,
                              uint64_t end, BOOL (^stop)(void)) {
    struct kevent watch;
    EV_SET(&watch, pid, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    if (kevent(queue, &watch, 1, NULL, 0, NULL) < 0) {
        if (errno == ESRCH) return SetupExited;
        stop();
        return SetupBusy;
    }
    EV_SET(&watch, descriptor, EVFILT_READ, EV_ADD | EV_ONESHOT, 0, 0, NULL);
    if (kevent(queue, &watch, 1, NULL, 0, NULL) == 0) {
        int event = nextEvent(queue, end);
        if (event == EVFILT_PROC) return SetupExited;
        if (event == EVFILT_READ && notify_post(acceptance(receipt).UTF8String) == NOTIFY_STATUS_OK)
            return SetupAccepted;
    }

    if (!stop()) return SetupBusy;
    // An acknowledgement queued after the deadline cannot win.
    uint64_t cleanup = clock_gettime_nsec_np(CLOCK_MONOTONIC) + 10 * NSEC_PER_SEC;
    int event;
    do { event = nextEvent(queue, cleanup); } while (event == EVFILT_READ);
    return event == EVFILT_PROC ? SetupExited : SetupBusy;
}

static int waitForSetup(pid_t (^launch)(NSString *), BOOL (^stop)(void), int timeoutMS) {
    NSString *receipt = [@"com.promptctl.hands.setup." stringByAppendingString:NSUUID.UUID.UUIDString];
    int descriptor, token;
    if (notify_register_file_descriptor(receipt.UTF8String, &descriptor, 0, &token) != NOTIFY_STATUS_OK)
        return SetupExited;
    int queue = kqueue();
    LaunchResult result = SetupExited;
    if (queue >= 0) {
        uint64_t end = clock_gettime_nsec_np(CLOCK_MONOTONIC) + timeoutMS * NSEC_PER_MSEC;
        pid_t pid = launch(receipt);
        if (pid > 0) result = presented(queue, pid, receipt, descriptor, end, stop);
        close(queue);
    }
    notify_cancel(token);
    return result;
}

int HandsOpenInstalled(void) {
    __block NSRunningApplication *instance;
    return waitForSetup(^pid_t(NSString *receipt) {
        NSWorkspaceOpenConfiguration *configuration = NSWorkspaceOpenConfiguration.configuration;
        configuration.createsNewApplicationInstance = YES;
        configuration.arguments = @[@"--finish-install", receipt];
        dispatch_semaphore_t launched = dispatch_semaphore_create(0);
        [NSWorkspace.sharedWorkspace openApplicationAtURL:NSBundle.mainBundle.bundleURL configuration:configuration
            completionHandler:^(NSRunningApplication *app, NSError *error) {
                instance = app;
                dispatch_semaphore_signal(launched);
            }];
        // Even a late completion must yield ownership before the installer restores.
        dispatch_semaphore_wait(launched, DISPATCH_TIME_FOREVER);
        return instance.processIdentifier;
    }, ^BOOL{ return [instance forceTerminate]; }, setupTimeoutMS);
}

static BOOL acknowledgeSetup(NSString *receipt) {
    int descriptor, token;
    if (notify_register_file_descriptor(acceptance(receipt).UTF8String, &descriptor, 0, &token) != NOTIFY_STATUS_OK)
        return NO;
    struct pollfd wait = {.fd = descriptor, .events = POLLIN};
    BOOL accepted = notify_post(receipt.UTF8String) == NOTIFY_STATUS_OK &&
        poll(&wait, 1, setupTimeoutMS) == 1 && (wait.revents & POLLIN);
    notify_cancel(token);
    return accepted;
}

// One serialized guide. The CoreAudio thread needs to reject a buffer after Close
// without entering AppKit, even if the window has been brought forward again.
static atomic_bool checking;

bool HandsChecking(void) {
    return atomic_load(&checking);
}

// Calls from the embedded interpreter always address this process. Authorization
// can outlive the setup window. The completion handler must not call into Python.
const char *HandsBundleID(void) {
    return NSBundle.mainBundle.bundleIdentifier.UTF8String;
}

int HandsMicStatus(void) {
    return (int)[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
}

void HandsAskMic(void) {
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {}];
}

// The numbers are the public callback ABI in daemon/application.py.
typedef NS_ENUM(int, HandsAction) {
    HandsOpen, HandsNext, HandsOther, HandsPoll, HandsShow, HandsTerminal, HandsQuit, HandsCheckSetup, HandsConnectPhone
};
typedef bool (*HandsCheck)(void *, HandsAction);

@interface HandsSetupWindow : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (strong) NSWindow *window;
@property (strong) NSTextField *title;
@property (strong) NSTextField *detail;
@property (strong) NSButton *action;
@property (strong) NSButton *alternative;
@property (strong) NSProgressIndicator *progress;
@property HandsCheck check;
@property BOOL busy;
@property (strong) NSNumber *afterStatus;
@property BOOL closing;
@property BOOL quitting;
@property BOOL terminating;
@property BOOL stopped;
@property (strong) NSStatusItem *hand;
@property (strong) NSMenuItem *state;
@property (strong) NSMenuItem *terminal;
@property (strong) NSMenuItem *phone;
@property (strong) NSImageView *code;
@property (strong) NSTimer *timer;
@property (strong) NSTextField *welcome;
@property (strong) NSTextField *overview;
@property (strong) NSTextField *hint;
@end

@implementation HandsSetupWindow

- (void)front {
    self.closing = NO;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    if (self.window.miniaturized) [self.window deminiaturize:nil];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    [self showVoice:nil];
    return YES;
}

- (void)finish {
    [NSDistributedNotificationCenter.defaultCenter removeObserver:self];
    [self.timer invalidate];
    [self.hand.menu cancelTracking];
    if (self.hand) [NSStatusBar.systemStatusBar removeStatusItem:self.hand];
    self.hand = nil;
    if (self.terminating) {
        [NSApp replyToApplicationShouldTerminate:YES];
        return;
    }
    [NSApp stop:nil];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
        location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil
        subtype:0 data1:0 data2:0] atStart:YES];
}

- (void)settle {
    if (self.busy) return;
    // All Python callbacks must return before the embedded interpreter exits.
    if (self.quitting && self.stopped) [self finish];
}

- (void)windowWillClose:(NSNotification *)notification {
    // [LAW:decomposition] Settings owns the Dock presence. The resident app owns the service.
    atomic_store(&checking, false);
    self.closing = YES;
    self.afterStatus = nil;
    self.code.image = nil;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
}

- (void)quit:(id)sender {
    if (self.quitting) return;
    self.quitting = YES;
    atomic_store(&checking, false);
    self.hand.button.title = @"Stopping…";
    self.state.title = @"Stopping Hands…";
    self.action.enabled = NO;
    self.alternative.enabled = NO;
    // The supervisor is independent of long guide actions. It can end the child while
    // a Terminal check is outstanding without running an AppKit event on that worker.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        bool stopped = self.check((__bridge void *)self, HandsQuit);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (stopped) {
                self.stopped = YES;
                [self settle];
            } else {
                self.quitting = NO;
                if (self.terminating) {
                    self.terminating = NO;
                    [NSApp replyToApplicationShouldTerminate:NO];
                }
                [self front];
                self.title.stringValue = @"Hands is still stopping";
                self.detail.stringValue = @"Choose Quit Hands again to finish closing voice.";
            }
        });
    });
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)app {
    self.terminating = YES;
    [self quit:nil];
    return NSTerminateLater;
}

- (void)showVoice:(id)sender {
    if (self.quitting) return;
    [self front];
    [self perform:HandsShow];
}

- (void)checkSetup:(id)sender {
    if (self.quitting) return;
    [self front];
    [self perform:HandsCheckSetup];
}

- (void)connectPhone:(id)sender {
    if (self.quitting) return;
    [self front];
    [self perform:HandsConnectPhone];
}

- (void)project:(id)sender {
    if (self.quitting) return;
    [self front];
    [self perform:HandsTerminal];
}

- (void)poll:(NSTimer *)timer {
    [self perform:HandsPoll];
}

- (void)refresh:(id)sender {
    [self perform:sender == self.alternative ? HandsOther : HandsNext];
}

- (void)perform:(HandsAction)action {
    if (self.quitting) return;
    if (self.busy) {
        // A page choice belongs to that page. A menu choice belongs to the live service.
        if (!HandsChecking() && action != HandsPoll && !self.afterStatus) self.afterStatus = @(action);
        return;
    }
    self.busy = YES;
    BOOL checkingPage = action != HandsPoll && action != HandsShow;
    if (checkingPage) {
        self.code.image = nil;
        atomic_store(&checking, true);
        self.action.enabled = NO;
        self.alternative.enabled = NO;
        self.title.stringValue = action == HandsOpen ? @"Checking this Mac…" :
            action == HandsConnectPhone ? @"Connecting phone…" :
            action == HandsTerminal ? @"Checking Terminal…" :
            action == HandsCheckSetup ? @"Checking Hands…" :
            action == HandsOther ? self.alternative.title : self.action.title;
        self.detail.stringValue = @"You can close this window and reopen Hands later.";
        self.progress.indeterminate = YES;
        [self.progress startAnimation:nil];
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            NSArray<NSString *> *arguments = NSProcessInfo.processInfo.arguments;
            if (action == HandsOpen && arguments.count == 3 && [arguments[1] isEqual:@"--finish-install"] &&
                !acknowledgeSetup(arguments[2])) {
                dispatch_async(dispatch_get_main_queue(), ^{ [self finish]; });
                return;
            }
            self.check((__bridge void *)self, action);
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            atomic_store(&checking, false);
            self.busy = NO;
            NSNumber *pending = self.afterStatus;
            self.afterStatus = nil;
            if (pending && !self.closing && !self.quitting) [self perform:(HandsAction)pending.intValue];
            if (checkingPage && !self.quitting) {
                [self.progress stopAnimation:nil];
                self.action.enabled = YES;
                self.alternative.enabled = YES;
            }
            [self settle];
        });
    });
}

- (void)showMenu:(NSString *)text detail:(NSString *)detail terminal:(BOOL)allowed {
    if (self.quitting) return;
    if (!allowed && (self.afterStatus.intValue == HandsTerminal || self.afterStatus.intValue == HandsConnectPhone))
        self.afterStatus = nil;
    self.state.title = detail ?: @"Voice needs setup";
    self.hand.button.title = text ?: @"✋";
    self.hand.button.toolTip = self.state.title;
    self.terminal.hidden = !allowed;
    self.phone.hidden = !allowed;
}

- (void)installMenus {
    NSMenu *bar = [NSMenu new];
    NSMenu *app = [[NSMenu alloc] initWithTitle:@"Hands"];
    [bar addItemWithTitle:@"Hands" action:nil keyEquivalent:@""].submenu = app;
    [app addItemWithTitle:@"Hide Hands" action:@selector(hide:) keyEquivalent:@"h"];
    [app addItem:NSMenuItem.separatorItem];
    // [LAW:single-enforcer] Every window dismissal goes through windowWillClose:.
    [app addItemWithTitle:@"Quit Settings" action:@selector(performClose:) keyEquivalent:@"q"].target = self.window;
    NSMenu *file = [[NSMenu alloc] initWithTitle:@"File"];
    [bar addItemWithTitle:@"File" action:nil keyEquivalent:@""].submenu = file;
    [file addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"].target = self.window;
    [file addItemWithTitle:@"Quit Settings" action:@selector(performClose:) keyEquivalent:@""].target = self.window;
    NSMenu *edit = [[NSMenu alloc] initWithTitle:@"Edit"];
    [bar addItemWithTitle:@"Edit" action:nil keyEquivalent:@""].submenu = edit;
    [edit addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [edit addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [edit addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [edit addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    NSApp.mainMenu = bar;

    self.hand = [NSStatusBar.systemStatusBar statusItemWithLength:NSVariableStatusItemLength];
    NSMenu *menu = [NSMenu new];
    self.state = [menu addItemWithTitle:@"" action:nil keyEquivalent:@""];
    [menu addItem:NSMenuItem.separatorItem];
    [menu addItemWithTitle:@"Settings…" action:@selector(showVoice:) keyEquivalent:@""].target = self;
    [menu addItemWithTitle:@"Check setup" action:@selector(checkSetup:) keyEquivalent:@""].target = self;
    self.terminal = [menu addItemWithTitle:@"Project Terminal…" action:@selector(project:) keyEquivalent:@""];
    self.terminal.target = self;
    self.phone = [menu addItemWithTitle:@"Connect phone" action:@selector(connectPhone:) keyEquivalent:@""];
    self.phone.target = self;
    [menu addItem:NSMenuItem.separatorItem];
    [menu addItemWithTitle:@"Quit Hands" action:@selector(quit:) keyEquivalent:@""].target = self;
    self.hand.menu = menu;
    [self showMenu:nil detail:nil terminal:NO];
}

- (NSTextField *)text:(NSString *)value size:(CGFloat)size bold:(BOOL)bold {
    NSTextField *field = [NSTextField wrappingLabelWithString:value];
    field.font = [NSFont systemFontOfSize:size weight:bold ? NSFontWeightSemibold : NSFontWeightRegular];
    field.selectable = YES;
    field.lineBreakMode = NSLineBreakByWordWrapping;
    field.preferredMaxLayoutWidth = 454;
    [field.widthAnchor constraintEqualToConstant:454].active = YES;
    return field;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 518, 512)
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    self.window = window;
    window.releasedWhenClosed = NO;
    window.title = @"Hands Settings";
    window.movableByWindowBackground = YES;
    [self installMenus];
    window.delegate = self;
    NSTextField *welcome = [self text:@"Work with Claude Code by voice" size:23 bold:YES];
    NSTextField *overview = [self text:@"Hands connects to Claude Code in your terminal. Setup will check Claude Code, connect a separate login for Hands, download speech models and walk you through microphone and talk key access."
        size:14 bold:NO];
    self.title = [self text:@"" size:17 bold:YES];
    self.detail = [self text:@"" size:13 bold:NO];
    self.code = [[NSImageView alloc] init];
    self.code.hidden = YES;
    self.code.imageScaling = NSImageScaleProportionallyDown;
    self.code.accessibilityLabel = @"Private phone pairing code";
    [self.code.widthAnchor constraintEqualToConstant:454].active = YES;
    [self.code.heightAnchor constraintEqualToConstant:244].active = YES;
    self.progress = [[NSProgressIndicator alloc] init];
    self.progress.displayedWhenStopped = NO;
    self.progress.style = NSProgressIndicatorStyleBar;
    [self.progress.widthAnchor constraintEqualToConstant:454].active = YES;
    NSTextField *resume = [self text:@"Close Settings to keep Hands in the menu bar." size:12 bold:NO];
    resume.textColor = NSColor.secondaryLabelColor;
    NSButton *close = [NSButton buttonWithTitle:@"Close" target:window action:@selector(performClose:)];
    close.keyEquivalent = @"\033";
    self.action = [NSButton buttonWithTitle:@"Check again" target:self action:@selector(refresh:)];
    self.action.keyEquivalent = @"\r";
    self.alternative = [NSButton buttonWithTitle:@"" target:self action:@selector(refresh:)];
    self.alternative.hidden = YES;
    NSStackView *buttons = [NSStackView stackViewWithViews:@[close, self.alternative, self.action]];
    buttons.spacing = 12;
    NSStackView *stack = [NSStackView stackViewWithViews:@[welcome, overview, self.title, self.progress, self.code, self.detail, resume, buttons]];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeLeading;
    stack.spacing = 14;
    stack.edgeInsets = NSEdgeInsetsMake(28, 32, 28, 32);
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    [window.contentView addSubview:stack];
    [NSLayoutConstraint activateConstraints:@[
        [stack.leadingAnchor constraintEqualToAnchor:window.contentView.leadingAnchor],
        [stack.topAnchor constraintEqualToAnchor:window.contentView.topAnchor],
        [stack.trailingAnchor constraintEqualToAnchor:window.contentView.trailingAnchor],
        [stack.bottomAnchor constraintLessThanOrEqualToAnchor:window.contentView.bottomAnchor]
    ]];
    [NSDistributedNotificationCenter.defaultCenter addObserver:self selector:@selector(showVoice:)
        name:@"com.promptctl.hands.show" object:@(NSProcessInfo.processInfo.processIdentifier).stringValue];
    self.welcome = welcome;
    self.overview = overview;
    self.hint = resume;
    [window center];
    [self front];
    [self perform:HandsOpen];
    self.timer = [NSTimer timerWithTimeInterval:0.2 target:self selector:@selector(poll:) userInfo:nil repeats:YES];
    [NSRunLoop.mainRunLoop addTimer:self.timer forMode:NSRunLoopCommonModes];
}
@end

void HandsMenu(const char *label, const char *detail, bool terminal) {
    NSString *title = label ? [NSString stringWithUTF8String:label] : nil;
    NSString *status = detail ? [NSString stringWithUTF8String:detail] : nil;
    dispatch_async(dispatch_get_main_queue(), ^{
        HandsSetupWindow *controller = (HandsSetupWindow *)NSApp.delegate;
        [controller showMenu:title detail:status terminal:terminal];
    });
}

void HandsFront(int pid) {
    NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    if ([app.bundleIdentifier isEqualToString:NSBundle.mainBundle.bundleIdentifier]) {
        [NSDistributedNotificationCenter.defaultCenter postNotificationName:@"com.promptctl.hands.show"
            object:@(pid).stringValue userInfo:nil deliverImmediately:YES];
    }
}

// [LAW:effects-at-boundaries] Copy the worker's strings before returning ownership to Python.
void HandsPage(void *context, const char *title, const char *detail, const char *action, const char *alternative, const char *code) {
    HandsSetupWindow *controller = (__bridge HandsSetupWindow *)context;
    NSString *heading = [NSString stringWithUTF8String:title];
    NSString *body = [NSString stringWithUTF8String:detail];
    NSString *button = [NSString stringWithUTF8String:action];
    NSString *other = alternative ? [NSString stringWithUTF8String:alternative] : @"";
    NSData *png = code ? [[NSData alloc] initWithBase64EncodedString:[NSString stringWithUTF8String:code] options:0] : nil;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (controller.quitting) return;
        if (controller.afterStatus.intValue == HandsNext || controller.afterStatus.intValue == HandsOther)
            controller.afterStatus = nil;
        BOOL showing = png && !controller.closing;
        controller.code.image = showing ? [[NSImage alloc] initWithData:png] : nil;
        controller.code.hidden = !showing;
        controller.welcome.hidden = showing;
        controller.overview.hidden = showing;
        controller.hint.hidden = showing;
        controller.title.stringValue = heading;
        controller.detail.stringValue = body;
        controller.action.title = button;
        controller.alternative.title = other;
        controller.alternative.hidden = other.length == 0;
    });
}

// The setup worker waits for the window to consume each update. A queued backlog of
// downloads must never overwrite the final page. Closing Settings only cancels the local audio test.
bool HandsProgress(const char *title, const char *detail) {
    __block bool open = false;
    dispatch_sync(dispatch_get_main_queue(), ^{
        HandsSetupWindow *controller = (HandsSetupWindow *)NSApp.delegate;
        if (controller && !controller.quitting) {
            controller.title.stringValue = [NSString stringWithUTF8String:title];
            controller.detail.stringValue = [NSString stringWithUTF8String:detail];
            open = true;
        }
    });
    return open;
}

void HandsGuide(HandsCheck check) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    HandsSetupWindow *controller = [[HandsSetupWindow alloc] init];
    controller.check = check;
    NSApp.delegate = controller;
    [NSApp run];
    NSApp.delegate = nil;
    controller.window.delegate = nil;
}
