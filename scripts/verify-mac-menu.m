// Exercise the actual dispatch and action callbacks without creating NSApplication,
// a status item, a Python interpreter or a window.
#import "../mac-app/setup.m"
#include <assert.h>

typedef NS_ENUM(int, Scenario) { Unchanged, Replaced, StillConnected, Disconnected, Setup, Phone, Quitting };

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
        assert(self.clicks == (self.scenario == Unchanged || self.scenario == StillConnected || self.scenario == Setup || self.scenario == Phone ? 1 : 0));
        CFRunLoopStop(CFRunLoopGetMain());
    }
}
@end

static bool check(void *context, HandsAction action) {
    MenuCheck *guide = (__bridge MenuCheck *)context;
    // The poll is still inside the worker callback while the user acts.
    switch (action) {
        case HandsPoll: {
            dispatch_sync(dispatch_get_main_queue(), ^{
                if (guide.scenario == Phone) {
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
            if (guide.scenario != Unchanged) HandsPage(context, "New choice", "", "Confirm", NULL, NULL);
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
            assert(guide.scenario == StillConnected);
            guide.clicks += 1;
            break;
        case HandsNext:
            assert(guide.scenario == Unchanged);
            guide.clicks += 1;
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

int main(void) {
    @autoreleasepool {
        alarm(10);
        assert(waitForSetup(^BOOL(NSString *receipt) { return NO; }, 0) == 1);
        assert(waitForSetup(^BOOL(NSString *receipt) { return YES; }, 0) == 1);
        assert(waitForSetup(^BOOL(NSString *receipt) {
            acknowledgeSetup(@[@"Hands", @"--finish-install", receipt]);
            return YES;
        }, 1000) == 0);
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
