// The main thread owns AppKit. Settings callbacks run in order alongside the resident voice service.
#import <AppKit/AppKit.h>
#import "mini-player.h"
#import <AVFoundation/AVFoundation.h>
#import <CoreServices/CoreServices.h>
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

static OSStatus automationStatus(const char *bundle, Boolean ask) {
    AEDesc target;
    OSStatus status = AECreateDesc(typeApplicationBundleID, bundle, strlen(bundle), &target);
    if (status != noErr) return status;
    status = AEDeterminePermissionToAutomateTarget(&target, typeWildCard, typeWildCard, ask);
    AEDisposeDesc(&target);
    return status;
}

int HandsAutomationStatus(const char *bundle) {
    // [LAW:effects-at-boundaries] A refresh checks without launching the terminal or asking for consent.
    return automationStatus(bundle, false);
}

void HandsAskAutomation(const char *bundle) {
    NSString *identifier = [NSString stringWithUTF8String:bundle];
    // [LAW:no-ambient-temporal-coupling] An unanswered macOS prompt must not hold the Settings callback or Quit.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        (void)automationStatus(identifier.UTF8String, true);
    });
}

// The numbers are the public callback ABI in daemon/application.py.
typedef NS_ENUM(int, HandsAction) {
    HandsOpen, HandsPoll = 3, HandsShow, HandsTerminal, HandsQuit, HandsHelp, HandsConnectPhone, HandsSaveKey, HandsDismiss,
    HandsChoose, HandsPlayerAction
};
typedef bool (*HandsCheck)(void *, HandsAction, const char *);

@interface HandsSetupWindow : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (strong) NSWindow *window;
@property (strong) HandsPlayer *player;
@property (strong) NSTextField *title;
@property (strong) NSTextField *detail;
@property (strong) NSTextField *results;
@property (strong) NSStackView *sidebar;
@property (strong) NSStackView *content;
@property (strong) NSStackView *buttons;
@property (strong) NSScrollView *scroll;
@property NSInteger pane;
@property (strong) NSSecureTextField *keyField;
@property HandsCheck check;
@property (strong) dispatch_queue_t callbacks;
@property BOOL busy;
@property (strong) NSNumber *afterStatus;
@property (strong) NSNumber *choice;
@property (copy) NSString *choiceInput;
@property BOOL closing;
@property BOOL quitting;
@property BOOL terminating;
@property BOOL stopped;
@property int restartPane;
@property BOOL dismissPending;
@property (strong) NSStatusItem *hand;
@property (strong) NSMenuItem *state;
@property (strong) NSMenuItem *terminal;
@property (strong) NSMenuItem *phone;
@property (strong) NSImageView *code;
@property (strong) NSTimer *timer;
@end

// Place short panes at the top of the viewport and let long ones scroll down.
@interface HandsContent : NSStackView
@end

@implementation HandsContent
- (BOOL)isFlipped { return YES; }
@end

@implementation HandsSetupWindow

- (instancetype)init {
    if ((self = [super init])) {
        // [LAW:single-enforcer] Quit cancels every admitted operation, including one still starting.
        _callbacks = dispatch_queue_create("com.promptctl.hands.settings", DISPATCH_QUEUE_SERIAL);
    }
    return self;
}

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
    [self.player.presentation present:nil];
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
    self.closing = YES;
    if (self.check) [self perform:HandsDismiss];
    self.keyField.stringValue = @"";
    self.afterStatus = nil;
    self.code.image = nil;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
}

- (void)quit:(id)sender {
    if (self.quitting) return;
    self.quitting = YES;
    NSString *previousLabel = self.hand.button.title;
    NSString *previousDetail = self.state.title;
    self.hand.button.title = @"Stopping…";
    self.state.title = @"Stopping Hands…";
    self.window.ignoresMouseEvents = YES;
    dispatch_async(self.callbacks, ^{
        bool stopped = self.check((__bridge void *)self, HandsQuit, NULL);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (stopped) {
                self.stopped = YES;
                [self settle];
            } else {
                self.restartPane = 0;
                self.quitting = NO;
                self.hand.button.title = previousLabel;
                self.state.title = previousDetail;
                self.window.ignoresMouseEvents = NO;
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

- (void)showHelp:(id)sender {
    if (self.quitting) return;
    [self front];
    [self perform:HandsHelp];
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

- (void)windowDidBecomeKey:(NSNotification *)notification {
    if (self.timer) [self perform:HandsShow];
}

- (void)selected:(NSButton *)sender {
    if (sender.tag == self.pane && sender.tag >= 20) sender.state = NSControlStateValueOn;
    if (sender.tag == HandsChoose) [self perform:HandsChoose input:sender.identifier];
    else [self perform:(HandsAction)sender.tag];
}

- (void)perform:(HandsAction)action {
    [self perform:action input:action == HandsSaveKey ? self.keyField.stringValue : nil];
}

- (void)perform:(HandsAction)action input:(NSString *)input {
    if (self.quitting) return;
    if (self.busy) {
        if (action == HandsDismiss) {
            self.dismissPending = YES;
            return;
        }
        if (action == HandsChoose || action == HandsSaveKey) {
            self.choice = @(action);
            self.choiceInput = input;
            if (action == HandsSaveKey) self.keyField.stringValue = @"";
            return;
        }
        // A poll cannot swallow a menu choice. A newer pane supersedes an earlier navigation.
        if (action != HandsPoll && (action != HandsShow || !self.afterStatus)) self.afterStatus = @(action);
        return;
    }
    self.busy = YES;
    if (action == HandsSaveKey) self.keyField.stringValue = @"";
    dispatch_async(self.callbacks, ^{
        @autoreleasepool {
            NSArray<NSString *> *arguments = NSProcessInfo.processInfo.arguments;
            if (action == HandsOpen && arguments.count == 3 && [arguments[1] isEqual:@"--finish-install"] &&
                !acknowledgeSetup(arguments[2])) {
                dispatch_async(dispatch_get_main_queue(), ^{ [self finish]; });
                return;
            }
            self.check((__bridge void *)self, action, input.UTF8String);
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            self.busy = NO;
            // [LAW:no-ambient-temporal-coupling] An accepted edit precedes dismissal and navigation.
            if (self.choice && !self.quitting) {
                NSInteger choice = self.choice.integerValue;
                NSString *choiceInput = self.choiceInput;
                self.choice = nil;
                self.choiceInput = nil;
                [self perform:(HandsAction)choice input:choiceInput];
                return;
            }
            if (self.dismissPending && !self.quitting) {
                self.dismissPending = NO;
                [self perform:HandsDismiss];
                return;
            }
            NSNumber *pending = self.afterStatus;
            self.afterStatus = nil;
            if (pending && !self.closing && !self.quitting) [self perform:(HandsAction)pending.intValue];
            [self settle];
        });
    });
}

- (void)showMenu:(NSString *)text detail:(NSString *)detail terminal:(BOOL)allowed {
    if (self.quitting) return;
    if (!allowed && self.afterStatus.intValue == HandsConnectPhone)
        self.afterStatus = nil;
    self.state.title = detail ?: @"Voice needs setup";
    self.hand.button.title = text ?: @"✋";
    self.hand.button.toolTip = self.state.title;
    self.terminal.hidden = NO;
    self.phone.hidden = !allowed;
}

- (void)attachPlayer:(HandsPlayer *)player toMenu:(NSMenu *)menu {
    self.player = player;
    __weak HandsSetupWindow *owner = self;
    self.player.presentation.send = ^(NSString *command, dispatch_block_t accepted) {
        HandsSetupWindow *guide = owner;
        if (!guide || guide.quitting) return;
        // [LAW:no-ambient-temporal-coupling] Each click precedes Quit on this queue. Closing
        // Settings discards pending navigation, never a Mini Player action.
        dispatch_async(guide.callbacks, ^{
            guide.check((__bridge void *)guide, HandsPlayerAction, command.UTF8String);
            dispatch_async(dispatch_get_main_queue(), accepted);
        });
    };
    [menu addItemWithTitle:@"Mini Player" action:nil keyEquivalent:@""].submenu = self.player.options;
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
    [self attachPlayer:[HandsPlayer new] toMenu:menu];
    [menu addItemWithTitle:@"Settings…" action:@selector(showVoice:) keyEquivalent:@""].target = self;
    [menu addItemWithTitle:@"How to use Hands" action:@selector(showHelp:) keyEquivalent:@""].target = self;
    self.terminal = [menu addItemWithTitle:@"Claude Code…" action:@selector(project:) keyEquivalent:@""];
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
    field.preferredMaxLayoutWidth = 458;
    [field.widthAnchor constraintEqualToConstant:458].active = YES;
    return field;
}

- (NSStackView *)column:(CGFloat)spacing {
    NSStackView *stack = [HandsContent new];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeLeading;
    stack.spacing = spacing;
    stack.translatesAutoresizingMaskIntoConstraints = NO;
    return stack;
}

- (void)render:(NSDictionary *)screen {
    if (self.quitting) return;
    if (self.choice.integerValue == HandsSaveKey && ![screen[@"keyField"] boolValue]) {
        self.choice = nil;
        self.choiceInput = nil;
    }
    BOOL resetScroll = self.pane != [screen[@"pane"] integerValue] || ![self.title.stringValue isEqual:screen[@"title"]];
    if (!self.sidebar.arrangedSubviews.count) {
        for (NSDictionary *tab in screen[@"tabs"]) {
            NSButton *item = [NSButton buttonWithTitle:tab[@"name"] target:self action:@selector(selected:)];
            item.tag = [tab[@"id"] integerValue];
            item.bezelStyle = NSBezelStyleRecessed;
            [item setButtonType:NSButtonTypePushOnPushOff];
            item.alignment = NSTextAlignmentLeft;
            item.controlSize = NSControlSizeLarge;
            item.image = [NSImage imageWithSystemSymbolName:tab[@"icon"] accessibilityDescription:nil];
            item.imagePosition = NSImageLeft;
            [item.widthAnchor constraintEqualToConstant:157].active = YES;
            [self.sidebar addArrangedSubview:item];
        }
    }
    NSInteger pane = [screen[@"pane"] integerValue];
    for (NSButton *item in self.sidebar.arrangedSubviews)
        item.state = item.tag == pane ? NSControlStateValueOn : NSControlStateValueOff;
    self.title.stringValue = screen[@"title"];
    self.detail.stringValue = screen[@"detail"];
    self.results.stringValue = screen[@"results"] ?: @"";
    self.results.hidden = self.results.stringValue.length == 0;
    NSData *png = [[NSData alloc] initWithBase64EncodedString:screen[@"image"] options:0];
    self.code.image = png.length && !self.closing ? [[NSImage alloc] initWithData:png] : nil;
    self.code.hidden = !self.code.image;
    for (NSView *view in self.buttons.arrangedSubviews) [view removeFromSuperview];
    if ([screen[@"keyField"] boolValue]) {
        if (!self.keyField) {
            self.keyField = [NSSecureTextField new];
            self.keyField.placeholderString = @"Anthropic API key";
            self.keyField.accessibilityLabel = @"Anthropic API key";
            [self.keyField.widthAnchor constraintEqualToConstant:420].active = YES;
        }
        [self.buttons addArrangedSubview:self.keyField];
        NSButton *save = [NSButton buttonWithTitle:@"Save API key" target:self action:@selector(selected:)];
        save.tag = HandsSaveKey;
        save.keyEquivalent = @"\r";
        [self.buttons addArrangedSubview:save];
        [self.window makeFirstResponder:self.keyField];
    } else {
        self.keyField = nil;
    }
    for (NSDictionary *choice in screen[@"buttons"]) {
        NSButton *button = [NSButton buttonWithTitle:choice[@"label"] target:self action:@selector(selected:)];
        button.tag = HandsChoose;
        button.identifier = choice[@"id"];
        button.controlSize = NSControlSizeLarge;
        if ([choice[@"note"] length]) {
            CGFloat width = MAX(158, button.fittingSize.width);
            [button.widthAnchor constraintEqualToConstant:width].active = YES;
            NSTextField *note = [NSTextField wrappingLabelWithString:choice[@"note"]];
            note.textColor = NSColor.secondaryLabelColor;
            [note.widthAnchor constraintEqualToConstant:442 - width].active = YES;
            NSStackView *row = [NSStackView stackViewWithViews:@[button, note]];
            row.spacing = 12;
            [self.buttons addArrangedSubview:row];
        } else {
            [self.buttons addArrangedSubview:button];
        }
    }
    [self.content layoutSubtreeIfNeeded];
    self.content.frame = NSMakeRect(0, 0, 514, self.content.fittingSize.height);
    if (resetScroll) [self.content scrollPoint:NSZeroPoint];
    self.pane = pane;
}

- (void)buildWindow {
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 716, 490)
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    self.window = window;
    window.releasedWhenClosed = NO;
    window.title = @"Hands Settings";
    window.movableByWindowBackground = YES;
    window.delegate = self;
    NSVisualEffectView *material = [NSVisualEffectView new];
    material.material = NSVisualEffectMaterialSidebar;
    material.translatesAutoresizingMaskIntoConstraints = NO;
    [window.contentView addSubview:material];
    self.sidebar = [self column:5];
    [material addSubview:self.sidebar];
    self.content = [self column:18];
    self.content.translatesAutoresizingMaskIntoConstraints = YES;
    self.content.edgeInsets = NSEdgeInsetsMake(26, 28, 26, 28);
    self.title = [self text:@"Hands" size:24 bold:YES];
    self.detail = [self text:@"Opening Settings…" size:14 bold:NO];
    self.results = [self text:@"" size:14 bold:NO];
    self.results.hidden = YES;
    self.buttons = [self column:10];
    self.code = [[NSImageView alloc] init];
    self.code.hidden = YES;
    self.code.imageScaling = NSImageScaleProportionallyDown;
    self.code.accessibilityLabel = @"Private phone pairing code";
    [self.code.widthAnchor constraintEqualToConstant:458].active = YES;
    [self.code.heightAnchor constraintEqualToConstant:215].active = YES;
    for (NSView *item in @[self.title, self.detail, self.code, self.buttons, self.results])
        [self.content addArrangedSubview:item];
    self.scroll = [NSScrollView new];
    self.scroll.hasVerticalScroller = YES;
    self.scroll.drawsBackground = NO;
    self.scroll.translatesAutoresizingMaskIntoConstraints = NO;
    self.scroll.documentView = self.content;
    [window.contentView addSubview:self.scroll];
    [NSLayoutConstraint activateConstraints:@[
        [material.leadingAnchor constraintEqualToAnchor:window.contentView.leadingAnchor],
        [material.topAnchor constraintEqualToAnchor:window.contentView.topAnchor],
        [material.bottomAnchor constraintEqualToAnchor:window.contentView.bottomAnchor],
        [material.widthAnchor constraintEqualToConstant:180],
        [self.sidebar.leadingAnchor constraintEqualToAnchor:material.leadingAnchor constant:11],
        [self.sidebar.topAnchor constraintEqualToAnchor:material.topAnchor constant:20],
        [self.scroll.leadingAnchor constraintEqualToAnchor:material.trailingAnchor],
        [self.scroll.topAnchor constraintEqualToAnchor:window.contentView.topAnchor],
        [self.scroll.trailingAnchor constraintEqualToAnchor:window.contentView.trailingAnchor],
        [self.scroll.bottomAnchor constraintEqualToAnchor:window.contentView.bottomAnchor]
    ]];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [self buildWindow];
    [self installMenus];
    [NSDistributedNotificationCenter.defaultCenter addObserver:self selector:@selector(showVoice:)
        name:@"com.promptctl.hands.show" object:@(NSProcessInfo.processInfo.processIdentifier).stringValue];
    [self.window center];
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

void HandsMiniPlayer(const char *json) {
    @autoreleasepool {
        // [LAW:effects-at-boundaries] The service calls from a worker. Only immutable data crosses to AppKit.
        NSData *data = json ? [NSData dataWithBytes:json length:strlen(json)] : nil;
        NSError *error = nil;
        NSDictionary *view = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&error] : nil;
        if (error) NSLog(@"Couldn’t read Mini Player state: %@", error.localizedDescription);
        dispatch_async(dispatch_get_main_queue(), ^{
            HandsSetupWindow *controller = (HandsSetupWindow *)NSApp.delegate;
            if (!controller.quitting) [controller.player.presentation present:view];
        });
    }
}

void HandsFront(int pid) {
    NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    if ([app.bundleIdentifier isEqualToString:NSBundle.mainBundle.bundleIdentifier]) {
        [NSDistributedNotificationCenter.defaultCenter postNotificationName:@"com.promptctl.hands.show"
            object:@(pid).stringValue userInfo:nil deliverImmediately:YES];
    }
}

// [LAW:effects-at-boundaries] Copy the immutable view before returning to Python.
void HandsScreen(void *context, const char *json) {
    HandsSetupWindow *controller = (__bridge HandsSetupWindow *)context;
    NSData *data = [NSData dataWithBytes:json length:strlen(json)];
    NSError *error = nil;
    id view = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    dispatch_async(dispatch_get_main_queue(), ^{
        if ([view isKindOfClass:NSDictionary.class]) {
            [controller render:view];
        } else {
            [controller render:@{@"pane": @(controller.pane), @"title": @"Couldn’t update Settings",
                @"detail": error.localizedDescription ?: @"Reopen Settings to try again.", @"image": @"", @"buttons": @[]}];
        }
    });
}

void HandsRestart(void *context, int pane) {
    HandsSetupWindow *controller = (__bridge HandsSetupWindow *)context;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (controller.quitting) return;
        controller.restartPane = pane;
        [controller quit:nil];
    });
}

int HandsGuide(HandsCheck check) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    HandsSetupWindow *controller = [[HandsSetupWindow alloc] init];
    controller.check = check;
    NSApp.delegate = controller;
    [NSApp run];
    NSApp.delegate = nil;
    controller.window.delegate = nil;
    return controller.stopped && !controller.terminating ? controller.restartPane : 0;
}
