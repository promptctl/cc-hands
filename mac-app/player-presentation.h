// The app's side of the Mini Player. Foundation is sufficient to make every presentation decision.
#import <Foundation/Foundation.h>

// [LAW:effects-at-boundaries] This is the complete window interface for an exchange.
// Bringing the panel forward uses the nonactivating order operation. There is no key-window request.
@protocol PlayerSurface
@property (readonly, getter=isVisible) BOOL visible;
- (void)renderPlayer:(NSDictionary *)view refreshContent:(BOOL)refresh;
- (void)orderFrontRegardless;
- (void)orderOut:(id)sender;
- (void)setAlphaValue:(CGFloat)value;
- (void)fadeThen:(dispatch_block_t)completion;
@end

@interface PlayerPresentation : NSObject
@property (weak, readonly) id<PlayerSurface> surface;
@property (copy, readonly) NSDictionary *snapshot;
@property (class, readonly) NSArray<NSString *> *panels;
@property (readonly) NSString *panel;
@property (readonly) BOOL expanded;
@property (readonly) BOOL resetScroll;
@property (readonly) NSDictionary *picker;
@property (readonly) NSString *selectionError;
@property (readonly) NSString *clearAction;
@property (readonly) NSString *pickerHeading;
@property (readonly) NSString *emptyMessage;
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
- (NSRect)contentFrame:(NSSize)size;
- (CGFloat)messageOffset:(NSRect)visible oldHeight:(CGFloat)oldHeight newHeight:(CGFloat)height;
@end

@implementation PlayerPresentation {
    NSUInteger _pendingHides;
    NSUInteger _revision;
}

+ (NSArray<NSString *> *)panels { return @[@"conversation", @"notices", @"sessions"]; }

- (instancetype)initWithSurface:(id<PlayerSurface>)surface {
    if ((self = [super init])) _surface = surface;
    return self;
}

- (void)choose:(NSString *)action {
    if ([action isEqual:@"context"]) action = self.expanded ? @"collapse" : @"conversation";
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
    BOOL visible = [view[@"visible"] boolValue];
    NSString *previousPanel = self.panel;
    id previousContent = self.picker ?: (id)self.lines;
    _resetScroll = ![view[@"size"] isEqual:_snapshot[@"size"]] || ![_snapshot[@"visible"] boolValue];
    _snapshot = [view copy];
    _resetScroll |= ![self.panel isEqual:previousPanel];
    // Activity, mute and messages from other panels leave the reader's position alone.
    BOOL refresh = _resetScroll || ![previousContent isEqual:(self.picker ?: (id)self.lines)];
    NSUInteger revision = ++_revision;
    id<PlayerSurface> surface = self.surface;
    [surface renderPlayer:_snapshot refreshContent:refresh];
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
    return _snapshot && ([item isEqual:mode] || [item isEqual:_snapshot[@"size"]] || [item isEqual:self.panel]);
}

- (NSString *)panel {
    id name = _snapshot[@"panel"];
    return [name isKindOfClass:NSString.class] ? name : @"";
}

- (BOOL)expanded { return self.panel.length != 0; }
- (NSDictionary *)picker { return [self.panel isEqual:@"sessions"] ? _snapshot[@"picker"] : nil; }
- (NSString *)selectionError {
    id error = self.picker[@"error"];
    return [error isKindOfClass:NSString.class] ? error : nil;
}
- (NSString *)clearAction {
    id action = self.picker[@"clear"];
    return [action isKindOfClass:NSString.class] ? action : nil;
}
- (NSString *)pickerHeading {
    return self.selectionError ?: self.picker[@"current"];
}
- (NSString *)emptyMessage {
    if (self.picker) return @"No open sessions on this Mac";
    return [self.panel isEqual:@"notices"] ? @"No notices yet" : @"No messages yet";
}
- (BOOL)dot { return !self.expanded && [_snapshot[@"size"] isEqual:@"dot"]; }
- (BOOL)preview { return !self.expanded && [_snapshot[@"size"] isEqual:@"medium"]; }
- (BOOL)showsMessages { return !self.picker && (self.expanded || self.preview || [_snapshot[@"size"] isEqual:@"large"]); }

- (NSArray<NSDictionary *> *)lines {
    NSArray *messages = _snapshot[@"messages"];
    if (self.picker) return nil;
    if (self.expanded) {
        BOOL notices = [self.panel isEqual:@"notices"];
        NSMutableArray *result = [NSMutableArray new];
        for (NSDictionary *message in messages) {
            if ([message[@"who"] isEqual:@"Notice"] == notices) [result addObject:message];
        }
        return result;
    }
    return self.preview && messages.count ? @[messages.lastObject] : messages;
}

- (CGFloat)messageOffset:(NSRect)visible oldHeight:(CGFloat)oldHeight newHeight:(CGFloat)height {
    if (self.preview) return 0;
    // Follow new lines at the bottom. Leave a reader who scrolled back in place.
    if (self.resetScroll || NSMaxY(visible) >= oldHeight - 1) return height;
    return NSMinY(visible);
}

- (NSRect)contentFrame:(NSSize)size {
    CGFloat top = self.picker ? 84 : self.expanded ? 54 : 15;
    return NSMakeRect(15, 58, size.width - 30, size.height - 58 - top);
}

- (NSRect)frameFrom:(NSRect)old onDesk:(NSRect)desk {
    NSSize size = NSMakeSize(280, 56);
    if (self.expanded) size = [_snapshot[@"size"] isEqual:@"large"] ? NSMakeSize(448, 440) : NSMakeSize(388, 356);
    else if (self.dot) size = NSMakeSize(26, 26);
    else if (self.preview) size = NSMakeSize(312, 122);
    else if (self.showsMessages) size = NSMakeSize(364, 288);
    // Keep the controls near the chosen corner, including on a second display.
    CGFloat x = NSMidX(old) < NSMidX(desk) ? NSMinX(old) : NSMaxX(old) - size.width;
    return NSMakeRect(MAX(NSMinX(desk), MIN(x, NSMaxX(desk) - size.width)),
        MAX(NSMinY(desk), MIN(NSMinY(old), NSMaxY(desk) - size.height)), size.width, size.height);
}
@end
