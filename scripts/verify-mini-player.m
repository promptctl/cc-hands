// Run the production presentation with an in-memory surface. This binary links only Foundation.
#import "../mac-app/player-presentation.h"
#include <assert.h>

@interface RecordingSurface : NSObject <PlayerSurface>
@property (getter=isVisible) BOOL visible;
@property NSUInteger orders;
@property CGFloat opacity;
@property (copy) NSDictionary *drawn;
@property BOOL refreshed;
@property (copy) dispatch_block_t completeFade;
@end

@implementation RecordingSurface
- (void)renderPlayer:(NSDictionary *)view refreshMessages:(BOOL)refresh {
    self.drawn = view;
    self.refreshed = refresh;
}
- (void)orderFrontRegardless { self.visible = YES; self.orders++; }
- (void)orderOut:(id)sender { self.visible = NO; }
- (void)setAlphaValue:(CGFloat)value { self.opacity = value; }
- (void)fadeThen:(dispatch_block_t)completion {
    self.opacity = 0;
    self.completeFade = completion;
}
@end

static void checkVisibility(void) {
    RecordingSurface *surface = [RecordingSurface new];
    PlayerPresentation *player = [[PlayerPresentation alloc] initWithSurface:surface];
    NSDictionary *idle = @{@"visible": @NO, @"size": @"small", @"fade": @YES};
    NSDictionary *active = @{@"visible": @YES, @"size": @"small", @"activity": @"Listening"};
    [player present:nil];
    assert(!surface.visible && ![player selected:@"auto"]);
    [player present:idle];
    assert(!surface.visible && !surface.completeFade && [player selected:@"auto"]);
    [player present:active];
    assert(surface.visible && surface.orders == 1);
    [player present:@{@"visible": @YES, @"size": @"small", @"activity": @"Thinking"}];
    assert([surface.drawn[@"activity"] isEqual:@"Thinking"] && surface.orders == 1);

    // [LAW:no-ambient-temporal-coupling] Deliver the first completion during a second
    // fade to the very same snapshot. Only that second completion may hide the panel.
    [player present:idle];
    dispatch_block_t late = surface.completeFade;
    assert(late && surface.opacity == 0);
    [player present:active];
    assert(surface.opacity == 1 && surface.visible && surface.orders == 1);
    [player present:idle];
    late();
    assert(surface.visible);
    surface.completeFade();
    assert(!surface.visible);

    [player present:active];
    [player present:idle];
    [player present:nil];
    assert(!surface.visible && !surface.drawn);
    [player present:active];
    surface.completeFade();
    assert(surface.visible && surface.opacity == 1);
}

static void checkActions(void) {
    RecordingSurface *surface = [RecordingSurface new];
    PlayerPresentation *player = [[PlayerPresentation alloc] initWithSurface:surface];
    NSMutableArray<NSString *> *commands = [NSMutableArray new];
    NSMutableArray<dispatch_block_t> *pending = [NSMutableArray new];
    player.send = ^(NSString *command, dispatch_block_t accepted) {
        [commands addObject:command];
        [pending addObject:accepted];
    };
    NSDictionary *visible = @{@"visible": @YES, @"size": @"small", @"pinned": @YES};
    [player present:visible];
    assert([player selected:@"stay"] && [player selected:@"small"]);
    [player choose:@"mic"];
    [player choose:@"output"];
    [player choose:@"hide"];
    assert(!surface.visible);
    // A visible poll is already queued, then two audio actions finish ahead of Hide.
    [player present:visible];
    pending[0]();
    pending[1]();
    [player present:visible];
    assert(!surface.visible && surface.orders == 1);
    pending[2]();
    [player present:@{@"visible": @NO, @"size": @"small", @"mic": @YES, @"output": @YES}];
    assert(!surface.visible && [player selected:@"auto"]);
    [player choose:@"show"];
    pending[3]();
    [player present:@{@"visible": @YES, @"size": @"small", @"mic": @YES, @"output": @YES}];
    assert(surface.visible && surface.orders == 2);
    assert([surface.drawn[@"mic"] boolValue] && [surface.drawn[@"output"] boolValue]);
    assert(([commands isEqual:@[@"mic", @"output", @"hide", @"show"]]));
    [pending removeAllObjects];
}

static void checkConversation(void) {
    RecordingSurface *surface = [RecordingSurface new];
    PlayerPresentation *player = [[PlayerPresentation alloc] initWithSurface:surface];
    NSDictionary *notice = @{@"who": @"Notice", @"text": @"Build finished."};
    NSString *reply = [@"All tests passed." stringByPaddingToLength:2400 withString:@" Details." startingAtIndex:0];
    NSArray *lines = @[@{@"who": @"You", @"text": @"How did it go?"}, @{@"who": @"Hands", @"text": reply}, notice];
    NSRect desk = NSMakeRect(-1440, 0, 1440, 900);
    NSRect corner = NSMakeRect(-266, 22, 244, 56);
    NSMutableDictionary *view = [@{@"visible": @YES, @"size": @"dot", @"messages": lines} mutableCopy];
    [player present:view];
    NSRect dot = [player frameFrom:corner onDesk:desk];
    assert(player.dot && !player.showsMessages && NSWidth(dot) == NSHeight(dot));
    view[@"size"] = @"small";
    [player present:view];
    NSRect small = [player frameFrom:dot onDesk:desk];
    assert(!player.dot && !player.showsMessages && NSWidth(small) > NSWidth(dot));
    [player choose:@"context"];
    assert(player.expanded && player.showsMessages && [player.lines isEqual:lines]);
    assert([player selected:@"small"] && surface.refreshed);
    [player choose:@"context"];
    assert(!player.showsMessages);
    view[@"size"] = @"medium";
    [player present:view];
    NSRect medium = [player frameFrom:small onDesk:desk];
    assert(player.preview && [player.lines isEqual:@[notice]]);
    [player choose:@"context"];
    assert(!player.preview && [player.lines isEqual:lines]);
    view[@"size"] = @"large";
    [player present:view];
    NSRect large = [player frameFrom:medium onDesk:desk];
    assert(!player.expanded && [player.lines isEqual:lines]);
    assert(NSHeight(small) < NSHeight(medium) && NSHeight(medium) < NSHeight(large));
    assert(NSMaxX(large) == NSMaxX(corner) && NSMinY(large) == NSMinY(corner));
    [player choose:@"context"];
    NSRect full = [player frameFrom:NSMakeRect(-1430, 780, 244, 56) onDesk:desk];
    assert(NSHeight(full) > NSHeight(large) && NSContainsRect(desk, full));
    // Keep the scroll position on the same text, refresh it when a new message arrives.
    view[@"output"] = @YES;
    [player present:view];
    assert(!surface.refreshed && player.expanded);
    view[@"messages"] = [lines arrayByAddingObject:@{@"who": @"Hands", @"text": @"Ready."}];
    [player present:view];
    assert(surface.refreshed && [player.lines.lastObject[@"text"] isEqual:@"Ready."]);
    assert(surface.orders == 1);
    [player present:nil];
    assert(!player.expanded && !player.lines);
}

int main(void) {
    @autoreleasepool {
        checkVisibility();
        checkActions();
        checkConversation();
        puts("Mini Player passed visibility, fade ordering, controls, sizes and conversation checks.");
    }
    return 0;
}
