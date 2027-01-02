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
- (void)renderPlayer:(NSDictionary *)view refreshContent:(BOOL)refresh {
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
    NSMutableDictionary *view = [@{@"visible": @YES, @"size": @"dot", @"messages": lines,
        @"panel": NSNull.null} mutableCopy];
    NSMutableArray *actions = [NSMutableArray new];
    player.send = ^(NSString *action, dispatch_block_t accepted) {
        [actions addObject:action];
        accepted();
    };
    NSArray *conversation = [lines subarrayWithRange:NSMakeRange(0, 2)];
    [player present:view];
    NSRect dot = [player frameFrom:corner onDesk:desk];
    assert(player.dot && !player.showsMessages && NSWidth(dot) == NSHeight(dot));
    view[@"size"] = @"small";
    [player present:view];
    NSRect small = [player frameFrom:dot onDesk:desk];
    assert(!player.dot && !player.showsMessages && NSWidth(small) > NSWidth(dot));
    [player choose:@"context"];
    assert([actions.lastObject isEqual:@"conversation"] && !player.expanded);
    view[@"panel"] = actions.lastObject;
    [player present:view];
    assert(player.expanded && player.showsMessages && [player.lines isEqual:conversation]);
    assert([player selected:@"small"] && surface.refreshed);
    view[@"panel"] = @"notices";
    [player present:view];
    assert([player.lines isEqual:@[notice]] && [player selected:@"notices"]);
    view[@"messages"] = [lines arrayByAddingObject:lines[0]];
    [player present:view];
    assert(!surface.refreshed && [player.lines isEqual:@[notice]]);
    view[@"messages"] = conversation;
    [player present:view];
    assert(surface.refreshed && !player.lines.count && [player.emptyMessage isEqual:@"No notices yet"]);
    [player choose:@"context"];
    assert([actions.lastObject isEqual:@"collapse"]);
    view[@"panel"] = NSNull.null;
    view[@"messages"] = lines;
    [player present:view];
    assert(!player.showsMessages && NSEqualRects(small, [player frameFrom:small onDesk:desk]));
    view[@"size"] = @"medium";
    [player present:view];
    NSRect medium = [player frameFrom:small onDesk:desk];
    assert(player.preview && [player.lines isEqual:@[notice]]);
    view[@"panel"] = @"conversation";
    [player present:view];
    assert(!player.preview && [player.lines isEqual:conversation]);
    view[@"size"] = @"large";
    view[@"panel"] = NSNull.null;
    [player present:view];
    NSRect large = [player frameFrom:medium onDesk:desk];
    assert(!player.expanded && [player.lines isEqual:lines]);
    assert(NSHeight(small) < NSHeight(medium) && NSHeight(medium) < NSHeight(large));
    assert(NSMaxX(large) == NSMaxX(corner) && NSMinY(large) == NSMinY(corner));
    view[@"panel"] = @"conversation";
    [player present:view];
    NSRect full = [player frameFrom:NSMakeRect(-1430, 780, 244, 56) onDesk:desk];
    assert(NSHeight(full) > NSHeight(large) && NSContainsRect(desk, full));
    // Keep the scroll position on the same text, refresh it when a new message arrives.
    view[@"output"] = @YES;
    [player present:view];
    assert(!surface.refreshed && player.expanded);
    view[@"messages"] = [lines arrayByAddingObject:@{@"who": @"Hands", @"text": @"Ready."}];
    [player present:view];
    assert(surface.refreshed && [player.lines.lastObject[@"text"] isEqual:@"Ready."]);
    assert([player messageOffset:NSMakeRect(0, 150, 400, 300) oldHeight:800 newHeight:830] == 150);
    assert([player messageOffset:NSMakeRect(0, 500, 400, 300) oldHeight:800 newHeight:830] == 830);
    assert(surface.orders == 1);
    [player present:nil];
    assert(!player.expanded && !player.lines);
}

static void checkPicker(void) {
    RecordingSurface *surface = [RecordingSurface new];
    PlayerPresentation *player = [[PlayerPresentation alloc] initWithSurface:surface];
    NSMutableArray *actions = [NSMutableArray new];
    player.send = ^(NSString *action, dispatch_block_t accepted) {
        [actions addObject:action];
        accepted();
    };
    assert(([PlayerPresentation.panels isEqual:@[@"conversation", @"notices", @"sessions"]]));
    NSDictionary *empty = @{@"current": @"No session selected", @"options": @[], @"clear": NSNull.null, @"error": NSNull.null};
    NSMutableDictionary *view = [@{@"visible": @YES, @"size": @"dot", @"panel": @"sessions", @"picker": empty} mutableCopy];
    [player present:view];
    assert(player.expanded && !player.dot && !player.showsMessages && player.resetScroll);
    assert([player selected:@"dot"] && [player selected:@"sessions"] && ![player selected:@"notices"]);
    assert(!player.clearAction && !player.selectionError && [player.pickerHeading isEqual:@"No session selected"]);
    assert([player.emptyMessage isEqual:@"No open sessions on this Mac"]);
    NSRect desk = NSMakeRect(0, 0, 1024, 768);
    NSRect full = [player frameFrom:NSMakeRect(990, 726, 26, 26) onDesk:desk];
    NSRect list = [player contentFrame:full.size];
    assert(NSContainsRect(desk, full) && NSHeight(list) >= 200);
    assert(NSMinY(list) >= 56 && NSMaxY(list) <= NSHeight(full) - 80);
    NSDictionary *shop = @{@"action": @"focus/123", @"label": @"Shop", @"selected": @NO};
    NSDictionary *other = @{@"action": @"focus/456", @"label": @"Other", @"selected": @YES};
    view[@"picker"] = @{@"current": @"Other", @"options": @[shop, other], @"clear": @"focus/none", @"error": NSNull.null};
    [player present:view];
    assert(surface.refreshed && !player.resetScroll && [player.pickerHeading isEqual:@"Other"]);
    NSString *pressed = player.picker[@"options"][0][@"action"];
    view[@"mic"] = @YES;
    view[@"messages"] = @[@{@"who": @"Hands", @"text": @"Hello"}];
    [player present:view];
    assert(!surface.refreshed && [surface.drawn[@"mic"] boolValue]);
    view[@"picker"] = @{@"current": @"Other", @"options": @[other, shop], @"clear": @"focus/none", @"error": NSNull.null};
    [player present:view];
    [player choose:pressed];
    assert([actions.lastObject isEqual:@"focus/123"] && [player.pickerHeading isEqual:@"Other"]);
    view[@"picker"] = @{@"current": @"Other", @"options": @[other], @"clear": @"focus/none", @"error": @"Closed"};
    [player present:view];
    assert(surface.refreshed && [player.pickerHeading isEqual:@"Closed"]);
    [player choose:player.clearAction];
    [player choose:@"context"];
    assert(([actions isEqual:@[@"focus/123", @"focus/none", @"collapse"]]));
    view[@"panel"] = NSNull.null;
    [view removeObjectForKey:@"picker"];
    [player present:view];
    assert(player.dot && !player.expanded && !player.picker && surface.orders == 1);
}

int main(void) {
    @autoreleasepool {
        checkVisibility();
        checkActions();
        checkConversation();
        checkPicker();
        puts("Mini Player passed visibility, fade ordering, controls, sizes, panels and session picker checks.");
    }
    return 0;
}
