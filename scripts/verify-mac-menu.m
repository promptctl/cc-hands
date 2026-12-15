// Exercise the actual dispatch and action callbacks without creating NSApplication,
// a status item, a Python interpreter or a window.
#import "../mac-app/setup.m"
#include <assert.h>

typedef NS_ENUM(int, Scenario) { Unchanged, Replaced, Quitting };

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
        assert(self.clicks == (self.scenario == Unchanged ? 1 : 0));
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
                [guide perform:HandsNext];
                if (guide.scenario == Quitting) [guide quit:nil];
            });
            if (guide.scenario == Replaced) HandsPage(context, "New choice", "", "Confirm", NULL);
            if (guide.scenario == Quitting) dispatch_semaphore_wait(guide.quitEntered, DISPATCH_TIME_FOREVER);
            break;
        }
        case HandsNext:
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
        for (Scenario scenario = Unchanged; scenario <= Quitting; scenario++) {
            MenuCheck *guide = [[MenuCheck alloc] init];
            guide.scenario = scenario;
            guide.check = check;
            guide.quitEntered = dispatch_semaphore_create(0);
            [guide perform:HandsPoll];
            CFRunLoopRun();
            assert(!guide.busy && (!guide.quitting || guide.stopped));
        }
        puts("Status read kept the current click, dropped a stale click and let Quit through.");
    }
    return 0;
}
