#import <AppKit/AppKit.h>

// Actions run on AppKit's thread. Python runs audio and networking on a separate loop.
typedef void (*Action)(const char *, const char *);
@interface HandsMenu : NSObject
@property(nonatomic) Action action;
@property(nonatomic, strong) NSStatusItem *item;
@property(nonatomic, strong) NSMenuItem *status;
@end

@implementation HandsMenu
- (void)pair:(id)sender {
    NSAlert *alert = [NSAlert new];
    alert.messageText = @"Connect Hands Client to a hub";
    alert.informativeText = @"Paste the private HTTPS link printed by hands phone on the hub.";
    NSSecureTextField *link = [[NSSecureTextField alloc] initWithFrame:NSMakeRect(0, 0, 360, 24)];
    alert.accessoryView = link;
    [alert addButtonWithTitle:@"Pair and Connect"];
    [alert addButtonWithTitle:@"Cancel"];
    alert.window.initialFirstResponder = link;
    [NSApp activateIgnoringOtherApps:YES];
    if ([alert runModal] == NSAlertFirstButtonReturn) self.action("pair", link.stringValue.UTF8String);
}
- (void)connect:(id)sender { self.action("connect", ""); }
- (void)disconnect:(id)sender { self.action("disconnect", ""); }
- (void)quit:(id)sender {
    [NSApp stop:nil];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined location:NSZeroPoint
        modifierFlags:0 timestamp:0 windowNumber:0 context:nil subtype:0 data1:0 data2:0] atStart:YES];
}
@end

static HandsMenu *menu;
void HandsFinish(void) { dispatch_async(dispatch_get_main_queue(), ^{ [menu quit:nil]; }); }
void HandsStatus(const char *raw) {
    NSString *message = [NSString stringWithUTF8String:raw];
    dispatch_async(dispatch_get_main_queue(), ^{
        menu.status.title = message;
        menu.item.button.toolTip = message;
    });
}
const char *HandsDevice(void) {
    NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
    NSString *device = [defaults stringForKey:@"HandsDevice"];
    if (!device) {
        device = [NSUUID UUID].UUIDString;
        [defaults setObject:device forKey:@"HandsDevice"];
    }
    return device.UTF8String;
}
void HandsRunMenu(Action action) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    menu = [HandsMenu new];
    menu.action = action;
    menu.item = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    menu.item.button.title = @"Hands";
    NSMenu *items = [NSMenu new];
    menu.status = [items addItemWithTitle:@"Disconnected" action:nil keyEquivalent:@""];
    [items addItem:[NSMenuItem separatorItem]];
    NSArray *titles = @[@"Pair with Hub…", @"Connect", @"Disconnect", @"Quit Hands Client"];
    NSArray *selectors = @[@"pair:", @"connect:", @"disconnect:", @"quit:"];
    for (NSUInteger i = 0; i < titles.count; ++i) {
        NSMenuItem *item = [items addItemWithTitle:titles[i] action:NSSelectorFromString(selectors[i]) keyEquivalent:@""];
        item.target = menu;
    }
    menu.item.menu = items;
    [NSApp finishLaunching];
    action("ready", "");
    [NSApp run];
    [[NSStatusBar systemStatusBar] removeStatusItem:menu.item];
    menu = nil;
}

const char *HandsBundleID(void) { return [NSBundle mainBundle].bundleIdentifier.UTF8String; }
const char *HandsBundlePath(void) { return [NSBundle mainBundle].bundlePath.fileSystemRepresentation; }
