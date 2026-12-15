// The main thread owns AppKit. One worker checks the installation at a time.
#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#include <stdatomic.h>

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

typedef void (*HandsCheck)(void *, bool);

@interface HandsSetupWindow : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (strong) NSWindow *window;
@property (strong) NSTextField *title;
@property (strong) NSTextField *detail;
@property (strong) NSButton *action;
@property (strong) NSButton *alternative;
@property (strong) NSProgressIndicator *progress;
@property HandsCheck check;
@property BOOL busy;
@property BOOL closing;
@end

@implementation HandsSetupWindow

- (void)front {
    self.closing = NO;
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    [self front];
    return YES;
}

- (void)finish {
    [NSApp stop:nil];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
        location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil
        subtype:0 data1:0 data2:0] atStart:YES];
}

- (void)windowWillClose:(NSNotification *)notification {
    atomic_store(&checking, false);
    self.closing = YES;
    // [LAW:no-ambient-temporal-coupling] Python can shut down only after the last callback returns.
    if (!self.busy) [self finish];
}

- (void)refresh:(id)sender {
    if (self.busy) return;
    self.busy = YES;
    atomic_store(&checking, true);
    self.action.enabled = NO;
    bool alternative = sender == self.alternative;
    self.alternative.enabled = NO;
    self.title.stringValue = sender ? [sender title] : @"Checking this Mac…";
    self.detail.stringValue = sender
        ? @"You can close this window and reopen Hands later."
        : @"Looking for your microphone and speakers. Hands won’t record anything during this check.";
    self.progress.indeterminate = YES;
    [self.progress startAnimation:nil];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            self.check((__bridge void *)self, alternative);
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            atomic_store(&checking, false);
            self.busy = NO;
            [self.progress stopAnimation:nil];
            self.action.enabled = YES;
            self.alternative.enabled = YES;
            if (self.closing) [self finish];
        });
    });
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
    window.title = @"Set up Hands";
    window.delegate = self;
    NSTextField *welcome = [self text:@"Work with Claude Code by voice" size:23 bold:YES];
    NSTextField *overview = [self text:@"Hands connects to Claude Code in your terminal. Setup will check Claude Code, connect a separate login for Hands, download speech models and walk you through microphone and talk key access."
        size:14 bold:NO];
    self.title = [self text:@"" size:17 bold:YES];
    self.detail = [self text:@"" size:13 bold:NO];
    self.progress = [[NSProgressIndicator alloc] init];
    self.progress.displayedWhenStopped = NO;
    self.progress.style = NSProgressIndicatorStyleBar;
    [self.progress.widthAnchor constraintEqualToConstant:454].active = YES;
    NSTextField *resume = [self text:@"You can close setup at any time. Open Hands in Applications to pick up where you left off." size:12 bold:NO];
    resume.textColor = NSColor.secondaryLabelColor;
    NSButton *close = [NSButton buttonWithTitle:@"Close" target:window action:@selector(performClose:)];
    close.keyEquivalent = @"\033";
    self.action = [NSButton buttonWithTitle:@"Check again" target:self action:@selector(refresh:)];
    self.action.keyEquivalent = @"\r";
    self.alternative = [NSButton buttonWithTitle:@"" target:self action:@selector(refresh:)];
    self.alternative.hidden = YES;
    NSStackView *buttons = [NSStackView stackViewWithViews:@[close, self.alternative, self.action]];
    buttons.spacing = 12;
    NSStackView *stack = [NSStackView stackViewWithViews:@[welcome, overview, self.title, self.progress, self.detail, resume, buttons]];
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
    [window center];
    [self front];
    [self refresh:nil];
}
@end

// [LAW:effects-at-boundaries] Copy the worker's strings before returning ownership to Python.
void HandsPage(void *context, const char *title, const char *detail, const char *action, const char *alternative) {
    HandsSetupWindow *controller = (__bridge HandsSetupWindow *)context;
    NSString *heading = [NSString stringWithUTF8String:title];
    NSString *body = [NSString stringWithUTF8String:detail];
    NSString *button = [NSString stringWithUTF8String:action];
    NSString *other = alternative ? [NSString stringWithUTF8String:alternative] : @"";
    dispatch_async(dispatch_get_main_queue(), ^{
        controller.title.stringValue = heading;
        controller.detail.stringValue = body;
        controller.action.title = button;
        controller.alternative.title = other;
        controller.alternative.hidden = other.length == 0;
    });
}

// The setup worker waits for the window to consume each update. A queued backlog of
// downloads must never overwrite the final page or keep downloading after Close.
bool HandsProgress(const char *title, const char *detail) {
    __block bool open = false;
    dispatch_sync(dispatch_get_main_queue(), ^{
        HandsSetupWindow *controller = (HandsSetupWindow *)NSApp.delegate;
        if (controller && HandsChecking()) {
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
