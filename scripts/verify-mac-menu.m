// Exercise the actual dispatch and action callbacks without creating NSApplication,
// a status item, a Python interpreter or a window.
#import "../mac-app/setup.m"
#include <assert.h>
#include <fcntl.h>
#include <sys/file.h>

typedef NS_ENUM(int, Scenario) { Unchanged, Replaced, StillConnected, Disconnected, Setup, Phone, Dismiss, Quitting };

@interface MenuCheck : HandsSetupWindow
@property Scenario scenario;
@property (strong) dispatch_semaphore_t quitEntered;
@property NSInteger clicks;
@property NSInteger quits;
@end

@implementation MenuCheck
- (void)finish {
    assert(self.scenario == Quitting && self.quits == 1 && self.clicks == 0);
    CFRunLoopStop(CFRunLoopGetMain());
}

- (void)settle {
    [super settle];
    if (!self.busy && self.scenario != Quitting) {
        assert(self.clicks == (self.scenario == Unchanged || self.scenario == StillConnected || self.scenario == Disconnected || self.scenario == Setup || self.scenario == Phone ? 1 : 0));
        CFRunLoopStop(CFRunLoopGetMain());
    }
}
@end

static bool check(void *context, HandsAction action, const char *input) {
    assert(!input);
    MenuCheck *guide = (__bridge MenuCheck *)context;
    // The poll is still inside the worker callback while the user acts.
    switch (action) {
        case HandsPoll: {
            dispatch_sync(dispatch_get_main_queue(), ^{
                if (guide.scenario == Dismiss) {
                    [guide windowWillClose:[NSNotification notificationWithName:NSWindowWillCloseNotification object:guide]];
                    assert(guide.closing && !guide.quitting && !guide.stopped);
                    [guide front];
                    assert(!guide.closing);
                } else if (guide.scenario == Phone) {
                    [guide perform:HandsConnectPhone];
                } else if (guide.scenario == Setup) {
                    [guide perform:HandsCheckSetup];
                } else if (guide.scenario == StillConnected || guide.scenario == Disconnected) {
                    [guide perform:HandsTerminal];
                    if (guide.scenario == Disconnected) [guide showMenu:nil detail:nil terminal:NO];
                } else {
                    [guide perform:HandsNext];
                }
                if (guide.scenario == Quitting) [guide quit:nil];
            });
            if (guide.scenario != Unchanged) HandsScreen(context, "{\"title\":\"New choice\",\"image\":\"\"}");
            if (guide.scenario == Quitting) dispatch_semaphore_wait(guide.quitEntered, DISPATCH_TIME_FOREVER);
            break;
        }
        case HandsConnectPhone:
            assert(guide.scenario == Phone && action == 8);
            guide.clicks += 1;
            break;
        case HandsCheckSetup:
            assert(guide.scenario == Setup && action == 7);
            guide.clicks += 1;
            break;
        case HandsTerminal:
            assert(guide.scenario == StillConnected || guide.scenario == Disconnected);
            guide.clicks += 1;
            break;
        case HandsNext:
            assert(guide.scenario == Unchanged);
            guide.clicks += 1;
            break;
        case HandsDismiss:
            assert(guide.scenario == Dismiss);
            break;
        case HandsQuit:
            guide.quits += 1;
            dispatch_semaphore_signal(guide.quitEntered);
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
        assert(result == SetupBusy && flock(version, LOCK_EX | LOCK_NB) < 0);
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
        for (Scenario scenario = Unchanged; scenario <= Quitting; scenario++) {
            MenuCheck *guide = [[MenuCheck alloc] init];
            guide.scenario = scenario;
            guide.check = check;
            guide.quitEntered = dispatch_semaphore_create(0);
            [guide perform:HandsPoll];
            CFRunLoopRun();
            assert(!guide.busy && (!guide.quitting || guide.stopped));
        }
        puts("Status read preserved valid page and menu clicks, dropped stale ones and let Quit through.");
    }
    return 0;
}
