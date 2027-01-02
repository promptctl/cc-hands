// The app's side of the Mini Player. Foundation is sufficient to make every presentation decision.
#import <Foundation/Foundation.h>

// [LAW:effects-at-boundaries] This is the complete window interface for an exchange.
// Bringing the panel forward uses the nonactivating order operation. There is no key-window request.
@protocol PlayerSurface
@property (readonly, getter=isVisible) BOOL visible;
- (void)renderPlayer:(NSDictionary *)view refreshMessages:(BOOL)refresh;
- (void)orderFrontRegardless;
- (void)orderOut:(id)sender;
- (void)setAlphaValue:(CGFloat)value;
- (void)fadeThen:(dispatch_block_t)completion;
@end

@interface PlayerPresentation : NSObject
@property (weak, readonly) id<PlayerSurface> surface;
@property (copy, readonly) NSDictionary *snapshot;
@property (readonly) BOOL expanded;
@property (copy) void (^send)(NSString *command, dispatch_block_t accepted);

- (instancetype)initWithSurface:(id<PlayerSurface>)surface;
- (void)present:(NSDictionary *)view;
- (void)choose:(NSString *)action;
- (BOOL)selected:(NSString *)item;
- (BOOL)dot;
- (BOOL)preview;
- (BOOL)showsMessages;
- (NSArray<NSDictionary *> *)lines;
- (NSRect)frameFrom:(NSRect)old onDesk:(NSRect)desk;
@end

@implementation PlayerPresentation {
    NSUInteger _pendingHides;
    NSUInteger _revision;
}

- (instancetype)initWithSurface:(id<PlayerSurface>)surface {
    if ((self = [super init])) _surface = surface;
    return self;
}

- (void)choose:(NSString *)action {
    if ([action isEqual:@"context"]) {
        _expanded = !_expanded;
        [self.surface renderPlayer:self.snapshot refreshMessages:YES];
        return;
    }
    BOOL hiding = [action isEqual:@"hide"];
    if (hiding) {
        _pendingHides++;
        [self.surface orderOut:nil];
    }
    self.send(action, ^{
        // The serial callback has accepted this click. Older publications have now drained.
        if (hiding) self->_pendingHides--;
    });
}

- (void)present:(NSDictionary *)view {
    if (_pendingHides && [view[@"visible"] boolValue]) return;
    BOOL resize = ![view[@"size"] isEqual:_snapshot[@"size"]];
    BOOL visible = [view[@"visible"] boolValue];
    if (resize || !visible) _expanded = NO;
    // A mute or activity update should leave the reader's scroll position alone.
    BOOL refresh = resize || ![_snapshot[@"visible"] boolValue] ||
        ![view[@"messages"] isEqual:_snapshot[@"messages"]];
    _snapshot = [view copy];
    NSUInteger revision = ++_revision;
    id<PlayerSurface> surface = self.surface;
    [surface renderPlayer:_snapshot refreshMessages:refresh];
    if (visible) {
        [surface setAlphaValue:1];
        if (!surface.visible) [surface orderFrontRegardless];
    } else if (surface.visible && [view[@"fade"] boolValue]) {
        [surface fadeThen:^{
            // [LAW:no-ambient-temporal-coupling] A later exchange owns the panel even if
            // the old animation completes after the new exchange has already appeared.
            if (self->_revision == revision) [self.surface orderOut:nil];
        }];
    } else {
        [surface orderOut:nil];
    }
}

- (BOOL)selected:(NSString *)item {
    NSString *mode = [_snapshot[@"pinned"] boolValue] ? @"stay" : @"auto";
    return _snapshot && ([item isEqual:mode] || [item isEqual:_snapshot[@"size"]]);
}

- (BOOL)dot { return [_snapshot[@"size"] isEqual:@"dot"]; }
- (BOOL)preview { return !_expanded && [_snapshot[@"size"] isEqual:@"medium"]; }
- (BOOL)showsMessages { return _expanded || self.preview || [_snapshot[@"size"] isEqual:@"large"]; }

- (NSArray<NSDictionary *> *)lines {
    NSArray *messages = _snapshot[@"messages"];
    return self.preview && messages.count ? @[messages.lastObject] : messages;
}

- (NSRect)frameFrom:(NSRect)old onDesk:(NSRect)desk {
    NSSize size = NSMakeSize(244, 56);
    if (self.dot) size = NSMakeSize(26, 26);
    else if (self.preview) size = NSMakeSize(312, 122);
    else if (self.showsMessages) size = _expanded && [_snapshot[@"size"] isEqual:@"large"] ?
        NSMakeSize(448, 440) : NSMakeSize(364, 288);
    // Keep the controls near the chosen corner, including on a second display.
    CGFloat x = NSMidX(old) < NSMidX(desk) ? NSMinX(old) : NSMaxX(old) - size.width;
    return NSMakeRect(MAX(NSMinX(desk), MIN(x, NSMaxX(desk) - size.width)),
        MAX(NSMinY(desk), MIN(NSMinY(old), NSMaxY(desk) - size.height)), size.width, size.height);
}
@end
