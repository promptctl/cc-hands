// Exercise dispatch and layout without presenting a window or running Hands.
#import "../mac-app/setup.m"
#include <assert.h>
#include <fcntl.h>
#include <sys/file.h>

typedef NS_ENUM(int, Scenario) { Refreshed, Replaced, StillConnected, Disconnected, Setup, Phone, Dismiss, SaveAndClose, Quitting };

@interface MenuCheck : HandsSetupWindow
@property Scenario scenario;
@property BOOL admitted;
@property NSInteger clicks;
@property NSInteger quits;
@property NSInteger choices;
@end

@implementation MenuCheck
- (void)finish {
    assert(self.scenario == Quitting && self.quits == 1 && self.clicks == 0);
    CFRunLoopStop(CFRunLoopGetMain());
}

- (void)settle {
    [super settle];
    if (!self.busy && self.scenario != Quitting) {
        assert(self.clicks == (self.scenario == SaveAndClose || self.scenario == Refreshed || self.scenario == StillConnected || self.scenario == Disconnected || self.scenario == Setup || self.scenario == Phone ? 1 : 0));
        assert(self.choices == (self.scenario == Refreshed || self.scenario == Replaced ? 1 : 0));
        CFRunLoopStop(CFRunLoopGetMain());
    }
}
@end

static void checkLayout(void) {
    [NSApplication sharedApplication];
    HandsSetupWindow *guide = [HandsSetupWindow new];
    [guide buildWindow];
    assert(!guide.window.isVisible && guide.window.movable);
    [guide.window.contentView layoutSubtreeIfNeeded];
    NSDictionary *panel = @{@"title": @"Account", @"pane": @21, @"image": @"",
        @"detail": @"Connect to Claude.", @"buttons": @[@{@"label": @"Switch Console account", @"note": @"Anthropic Console"}]};
    [guide render:panel];
    [guide.window.contentView layoutSubtreeIfNeeded];
    NSRect title = [guide.title convertRect:guide.title.bounds toView:guide.scroll];
    assert(NSContainsRect(guide.scroll.bounds, title));
    assert(guide.scroll.flipped && NSMinY(title) < 60);
    NSMutableDictionary *projects = panel.mutableCopy;
    projects[@"pane"] = @25;
    projects[@"title"] = @"Claude Code";
    projects[@"detail"] = @"Enable the plugin, then refresh projects.";
    projects[@"buttons"] = @[@{@"label": @"Enable project command"}, @{@"label": @"Open Automation settings"}];
    projects[@"results"] = [@"Open projects\n" stringByPaddingToLength:1800
        withString:@"\nProject · Open, waiting to connect" startingAtIndex:0];
    [guide render:projects];
    [guide.window.contentView layoutSubtreeIfNeeded];
    NSView *automation = guide.buttons.arrangedSubviews.lastObject;
    NSRect grant = [automation convertRect:automation.bounds toView:guide.scroll];
    assert(NSContainsRect(guide.scroll.bounds, grant));
    assert(!guide.results.hidden && NSHeight(guide.content.frame) > NSHeight(guide.scroll.bounds));
    [guide render:panel];
    assert(guide.results.hidden);
    NSMutableDictionary *form = panel.mutableCopy;
    form[@"title"] = @"Speech files";
    form[@"detail"] = [@"Streaming and final transcription.\n" stringByPaddingToLength:1800
        withString:@"An extra voice.\n" startingAtIndex:0];
    [guide render:form];
    assert(NSHeight(guide.content.frame) > NSHeight(guide.scroll.bounds));
    assert(NSMinY(guide.scroll.documentVisibleRect) == 0);
    form = panel.mutableCopy;
    form[@"keyField"] = @YES;
    [guide render:form];
    assert(guide.keyField && guide.keyField.window == guide.window);
    [guide render:panel];
    assert(!guide.keyField && !guide.window.isVisible);
}

static bool check(void *context, HandsAction action, const char *input) {
    assert(!input || action == HandsSaveKey || action == HandsChoose);
    MenuCheck *guide = (__bridge MenuCheck *)context;
    // The poll is still inside the worker callback while the user acts.
    switch ((int)action) {
        case HandsPoll: {
            dispatch_sync(dispatch_get_main_queue(), ^{
                if (guide.scenario == SaveAndClose) {
                    guide.keyField = [NSSecureTextField new];
                    guide.keyField.stringValue = @"fixture";
                    [guide perform:HandsSaveKey];
                    [guide windowWillClose:[NSNotification notificationWithName:NSWindowWillCloseNotification object:guide]];
                    assert(guide.keyField.stringValue.length == 0);
                } else if (guide.scenario == Dismiss) {
                    [guide windowWillClose:[NSNotification notificationWithName:NSWindowWillCloseNotification object:guide]];
                    assert(guide.closing && !guide.quitting && !guide.stopped);
                    [guide front];
                    assert(!guide.closing);
                } else if (guide.scenario == Phone) {
                    [guide perform:HandsConnectPhone];
                } else if (guide.scenario == Setup) {
                    [guide perform:HandsHelp];
                } else if (guide.scenario == StillConnected || guide.scenario == Disconnected) {
                    [guide perform:HandsTerminal];
                    if (guide.scenario == Disconnected) [guide showMenu:nil detail:nil terminal:NO];
                } else {
                    [guide buildWindow];
                    [guide render:@{@"title": @"Hands", @"pane": @20, @"detail": @"", @"image": @"",
                        @"buttons": @[@{@"id": @"downloads", @"label": @"Downloads", @"note": @"20 MB left"}]}];
                    NSStackView *row = (NSStackView *)guide.buttons.arrangedSubviews.firstObject;
                    NSButton *button = (NSButton *)row.arrangedSubviews.firstObject;
                    [guide selected:button];
                }
                if (guide.scenario == Quitting) [guide quit:nil];
            });
            if (guide.scenario == Refreshed) {
                HandsScreen(context, "{\"title\":\"Hands\",\"pane\":20,\"detail\":\"\",\"image\":\"\",\"buttons\":["
                    "{\"id\":\"start\",\"label\":\"Start voice\"},"
                    "{\"id\":\"downloads\",\"label\":\"Downloads\",\"note\":\"10 MB left\"}]}");
            } else if (guide.scenario == Replaced) {
                HandsScreen(context, "{\"title\":\"Hands\",\"pane\":20,\"detail\":\"\",\"image\":\"\",\"buttons\":["
                    "{\"id\":\"start\",\"label\":\"Start voice\"}]}");
            } else if (guide.scenario != SaveAndClose) {
                HandsScreen(context, "{\"title\":\"New choice\",\"image\":\"\"}");
            }
            if (guide.scenario == Quitting) guide.admitted = YES;
            break;
        }
        case HandsConnectPhone:
            assert(guide.scenario == Phone && action == 8);
            guide.clicks += 1;
            break;
        case HandsHelp:
            assert(guide.scenario == Setup && action == 7);
            guide.clicks += 1;
            break;
        case HandsTerminal:
            assert(guide.scenario == StillConnected || guide.scenario == Disconnected);
            guide.clicks += 1;
            break;
        case HandsChoose:
            assert(guide.scenario == Refreshed || guide.scenario == Replaced);
            assert(input && strcmp(input, "downloads") == 0);
            guide.choices += 1;
            // The daemon owns the accepted choices. An old token never activates the new first row.
            if (guide.scenario == Refreshed) guide.clicks += 1;
            break;
        case HandsSaveKey:
            assert(guide.scenario == SaveAndClose && input && strcmp(input, "fixture") == 0);
            guide.clicks += 1;
            break;
        case HandsDismiss:
            assert(guide.scenario == Dismiss || (guide.scenario == SaveAndClose && guide.clicks == 1));
            break;
        case HandsQuit:
            guide.quits += 1;
            assert(guide.admitted);
            break;
        default:
            abort();
    }
    return true;
}

// A real, windowless process takes the launcher's shared version lock. The pipes
// let the test put presentation on either side of the installer's decision.
static char receive(int fd) {
    char value;
    assert(read(fd, &value, 1) == 1);
    return value;
}

static int holder(const char *path, NSString *receipt) {
    assert(open(path, O_RDONLY | O_SHLOCK | O_NONBLOCK) >= 0);
    assert(write(STDOUT_FILENO, "L", 1) == 1);
    switch (receive(STDIN_FILENO)) {
        case 'P':
            assert(acknowledgeSetup(receipt));
            assert(write(STDOUT_FILENO, "A", 1) == 1);
            break;
        case 'T':
            // Timeout was chosen with this process still alive. A presentation now is too late.
            assert(notify_post(receipt.UTF8String) == NOTIFY_STATUS_OK);
            assert(write(STDOUT_FILENO, "T", 1) == 1);
            break;
        case 'X':
            return 0;
        default:
            abort();
    }
    assert(receive(STDIN_FILENO) == 'X');
    return 0;
}

static void handoff(char action) {
    char path[] = "/tmp/hands-install.XXXXXXXX";
    int version = mkstemp(path);
    assert(version >= 0);
    NSTask *task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:NSProcessInfo.processInfo.arguments[0]];
    NSPipe *control = NSPipe.pipe, *status = NSPipe.pipe;
    task.standardInput = control;
    task.standardOutput = status;
    int send = control.fileHandleForWriting.fileDescriptor;
    int readStatus = status.fileHandleForReading.fileDescriptor;
    __block BOOL stopped = NO;
    NSString *file = @(path);
    int result = waitForSetup(^pid_t(NSString *receipt) {
        task.arguments = @[file, receipt];
        assert([task launchAndReturnError:NULL]);
        assert(receive(readStatus) == 'L');
        assert(flock(version, LOCK_EX | LOCK_NB) < 0 && errno == EWOULDBLOCK);
        if (action == 'P' || action == 'X') assert(write(send, &action, 1) == 1);
        return task.processIdentifier;
    }, ^BOOL{
        if (action == 'R') return NO;
        assert(action == 'T');
        assert(write(send, "T", 1) == 1);
        assert(receive(readStatus) == 'T');
        stopped = YES;
        [task terminate];
        return YES;
    }, action == 'T' || action == 'R' ? 0 : 5000);
    assert(stopped == (action == 'T'));
    if (action == 'R') {
        // [LAW:behavior-not-structure] The installer reads exit status 75, independently of SetupBusy.
        assert(result == 75 && flock(version, LOCK_EX | LOCK_NB) < 0);
        assert(write(send, "X", 1) == 1);
    } else if (action == 'P') {
        assert(result == SetupAccepted && receive(readStatus) == 'A');
        assert(flock(version, LOCK_EX | LOCK_NB) < 0);
        assert(write(send, "X", 1) == 1);
    } else {
        // Before waiting on NSTask, the installer must be able to take the restoration lock.
        assert(result == SetupExited && flock(version, LOCK_EX | LOCK_NB) == 0);
    }
    [task waitUntilExit];
    assert(flock(version, LOCK_EX | LOCK_NB) == 0);
    close(version);
    unlink(path);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        alarm(15);
        if (argc == 3) return holder(argv[1], @(argv[2]));
        assert(waitForSetup(^pid_t(NSString *receipt) { return 0; }, ^BOOL{ abort(); }, 0) == SetupExited);
        handoff('X');
        handoff('T');
        handoff('R');
        handoff('P');
        puts("Early exit and stalled setup released the version lock. Only accepted setup continued.");
        [NSApplication sharedApplication];
        for (Scenario scenario = Refreshed; scenario <= Quitting; scenario++) {
            MenuCheck *guide = [[MenuCheck alloc] init];
            guide.scenario = scenario;
            guide.check = check;
            [guide perform:HandsPoll];
            CFRunLoopRun();
            assert(!guide.busy && (!guide.quitting || guide.stopped));
        }
        checkLayout();
        puts("Status read preserved valid page and menu clicks, dropped stale ones and let Quit through.");
    }
    return 0;
}
