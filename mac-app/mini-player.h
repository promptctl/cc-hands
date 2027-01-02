// The hand owns one nonactivating panel. The service decides what to show and when.
#import <AppKit/AppKit.h>
#import "player-presentation.h"

@interface HandsPlayerButton : NSButton
@end

@implementation HandsPlayerButton
- (BOOL)acceptsFirstMouse:(NSEvent *)event { return YES; }
@end

@interface HandsPlayer : NSPanel <PlayerSurface>
@property (strong) PlayerPresentation *presentation;
@property (strong) NSMenu *options;
@property (strong) NSVisualEffectView *surface;
@property (strong) NSView *dot;
@property (strong) NSTextField *name;
@property (strong) NSTextField *activity;
@property (strong) NSButton *pet;
@property (strong) NSButton *mic;
@property (strong) NSButton *output;
@property (strong) NSButton *more;
@property (strong) NSScrollView *scroll;
@property (strong) NSTextField *messages;
@end

@implementation HandsPlayer
- (BOOL)canBecomeKeyWindow { return NO; }
- (BOOL)canBecomeMainWindow { return NO; }

- (instancetype)init {
    if ((self = [super initWithContentRect:NSMakeRect(0, 0, 244, 56)
        styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        backing:NSBackingStoreBuffered defer:NO])) {
        self.title = @"Hands Mini Player";
        self.floatingPanel = YES;
        self.hidesOnDeactivate = NO;
        self.movableByWindowBackground = YES;
        self.level = NSFloatingWindowLevel;
        self.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorFullScreenAuxiliary | NSWindowCollectionBehaviorIgnoresCycle;
        self.backgroundColor = NSColor.clearColor;
        self.opaque = NO;
        self.hasShadow = YES;
        self.releasedWhenClosed = NO;
        self.appearance = [NSAppearance appearanceNamed:NSAppearanceNameVibrantDark];
        NSRect desk = NSScreen.mainScreen.visibleFrame;
        [self setFrameOrigin:NSMakePoint(NSMaxX(desk) - NSWidth(self.frame) - 22, NSMinY(desk) + 22)];

        _surface = [[NSVisualEffectView alloc] initWithFrame:self.contentView.bounds];
        _surface.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        _surface.material = NSVisualEffectMaterialHUDWindow;
        _surface.state = NSVisualEffectStateActive;
        _surface.wantsLayer = YES;
        _surface.layer.masksToBounds = YES;
        _surface.layer.borderColor = [NSColor colorWithWhite:1 alpha:0.20].CGColor;
        _surface.layer.borderWidth = 1;
        [self.contentView addSubview:_surface];

        _dot = [NSView new];
        _dot.wantsLayer = YES;
        _name = [NSTextField labelWithString:@"Hands"];
        _name.font = [NSFont systemFontOfSize:13 weight:NSFontWeightSemibold];
        _activity = [NSTextField labelWithString:@""];
        _activity.font = [NSFont systemFontOfSize:11.5 weight:NSFontWeightMedium];
        _pet = [self button:@"context" action:@selector(command:)];
        _pet.image = [NSImage imageWithSystemSymbolName:@"pawprint.fill" accessibilityDescription:nil];
        _pet.symbolConfiguration = [NSImageSymbolConfiguration configurationWithPointSize:18 weight:NSFontWeightMedium];
        _mic = [self button:@"mic" action:@selector(command:)];
        _output = [self button:@"output" action:@selector(command:)];
        _more = [self button:@"more" action:@selector(showOptions:)];
        _more.image = [NSImage imageWithSystemSymbolName:@"ellipsis" accessibilityDescription:nil];
        _more.toolTip = _more.accessibilityLabel = @"Mini Player options";
        _more.layer.backgroundColor = NSColor.clearColor.CGColor;
        _more.contentTintColor = NSColor.whiteColor;

        _scroll = [NSScrollView new];
        _scroll.drawsBackground = NO;
        _scroll.hasVerticalScroller = YES;
        _scroll.autohidesScrollers = YES;
        _messages = [NSTextField wrappingLabelWithString:@""];
        _scroll.documentView = _messages;
        for (NSView *view in @[_dot, _name, _activity, _pet, _mic, _output, _more, _scroll])
            [_surface addSubview:view];

        _options = [[NSMenu alloc] initWithTitle:@"Mini Player"];
        _options.autoenablesItems = NO;
        for (NSArray *entry in @[@[@"show", @"Show"], @[@"hide", @"Hide"], @[],
                @[@"auto", @"Auto"], @[@"stay", @"Stay Visible"], @[],
                @[@"dot", @"Dot"], @[@"small", @"Small"], @[@"medium", @"Medium"], @[@"large", @"Large"]]) {
            if (!entry.count) {
                [_options addItem:NSMenuItem.separatorItem];
                continue;
            }
            NSMenuItem *item = [_options addItemWithTitle:entry.lastObject action:@selector(command:) keyEquivalent:@""];
            item.identifier = entry.firstObject;
            item.target = self;
        }
        _presentation = [[PlayerPresentation alloc] initWithSurface:self];
        [_presentation present:nil];
    }
    return self;
}

- (NSButton *)button:(NSString *)name action:(SEL)action {
    NSButton *button = [[HandsPlayerButton alloc] initWithFrame:NSMakeRect(0, 0, 32, 32)];
    button.identifier = name;
    button.bordered = NO;
    button.title = @"";
    button.imagePosition = NSImageOnly;
    button.symbolConfiguration = [NSImageSymbolConfiguration configurationWithPointSize:14 weight:NSFontWeightMedium];
    button.target = self;
    button.action = action;
    button.wantsLayer = YES;
    button.layer.cornerRadius = 16;
    button.layer.backgroundColor = [NSColor colorWithWhite:1 alpha:0.12].CGColor;
    return button;
}

- (void)command:(id)sender {
    [self.presentation choose:[sender identifier]];
}

- (void)showOptions:(NSButton *)sender {
    [[self.options copy] popUpMenuPositioningItem:nil atLocation:NSMakePoint(0, NSHeight(sender.bounds)) inView:sender];
}

- (void)updateButton:(NSButton *)button device:(NSString *)device icon:(NSString *)icon {
    BOOL muted = [self.presentation.snapshot[button.identifier] boolValue];
    BOOL available = [self.presentation.snapshot[[button.identifier stringByAppendingString:@"_available"]] boolValue];
    NSString *symbol = muted || !available ? [icon stringByAppendingString:@".slash.fill"] :
        [icon isEqual:@"mic"] ? @"mic.fill" : @"speaker.wave.2.fill";
    button.image = [NSImage imageWithSystemSymbolName:symbol accessibilityDescription:nil];
    button.enabled = available;
    button.contentTintColor = muted ? [NSColor colorWithSRGBRed:1 green:0.64 blue:0.61 alpha:1] : NSColor.whiteColor;
    button.layer.backgroundColor = muted ? [NSColor colorWithSRGBRed:0.50 green:0.09 blue:0.10 alpha:0.66].CGColor :
        [NSColor colorWithWhite:1 alpha:0.12].CGColor;
    button.toolTip = button.accessibilityLabel = available ?
        [NSString stringWithFormat:@"%@ %@", muted ? @"Unmute" : @"Mute", device] :
        [NSString stringWithFormat:@"%@ unavailable", device];
}

// [LAW:one-source-of-truth] The preview and expanded transcript are two readings of the same routed lines.
- (void)showMessages:(NSArray<NSDictionary *> *)lines preview:(BOOL)preview {
    NSMutableAttributedString *text = [NSMutableAttributedString new];
    for (NSDictionary *line in lines) {
        NSString *who = line[@"who"];
        NSColor *color = [who isEqual:@"Notice"] ? NSColor.systemOrangeColor :
            [who isEqual:@"Hands"] ? NSColor.systemTealColor : NSColor.lightGrayColor;
        NSString *heading = [NSString stringWithFormat:@"%@%@\n", text.length ? @"\n\n" : @"", who];
        [text appendAttributedString:[[NSAttributedString alloc] initWithString:heading attributes:@{
            NSFontAttributeName: [NSFont systemFontOfSize:11 weight:NSFontWeightSemibold],
            NSForegroundColorAttributeName: color}]];
        NSString *body = line[@"text"];
        if (preview) body = [body stringByReplacingOccurrencesOfString:@"\n" withString:@" "];
        [text appendAttributedString:[[NSAttributedString alloc] initWithString:body attributes:@{
            NSFontAttributeName: [NSFont systemFontOfSize:13],
            NSForegroundColorAttributeName: NSColor.whiteColor}]];
    }
    if (!text.length) [text appendAttributedString:[[NSAttributedString alloc] initWithString:@"No messages yet"
        attributes:@{NSForegroundColorAttributeName:NSColor.secondaryLabelColor}]];
    self.messages.maximumNumberOfLines = preview ? 3 : 0;
    self.messages.lineBreakMode = preview ? NSLineBreakByTruncatingTail : NSLineBreakByWordWrapping;
    self.messages.cell.truncatesLastVisibleLine = preview;
    self.messages.attributedStringValue = text;
    self.scroll.hasVerticalScroller = !preview;
    CGFloat width = self.scroll.contentSize.width;
    self.messages.preferredMaxLayoutWidth = width;
    CGFloat height = preview ? self.scroll.contentSize.height : ceil(self.messages.fittingSize.height);
    self.messages.frame = NSMakeRect(0, 0, width, height);
    [self.messages scrollPoint:NSMakePoint(0, preview ? 0 : height)];
}

- (void)layoutPlayer:(BOOL)refreshMessages {
    PlayerPresentation *state = self.presentation;
    BOOL dot = state.dot;
    NSRect desk = (self.screen ?: NSScreen.mainScreen).visibleFrame;
    NSRect old = self.frame;
    NSRect player = [state frameFrom:old onDesk:desk];
    CGFloat width = NSWidth(player), height = NSHeight(player);
    if (!NSEqualRects(player, old)) {
        [self setFrame:player display:YES];
        [self invalidateShadow];
    }
    self.surface.layer.cornerRadius = state.showsMessages ? 20 : height / 2;
    for (NSView *view in @[self.name, self.activity, self.pet, self.mic, self.output, self.more]) view.hidden = dot;
    self.dot.frame = dot ? NSMakeRect(6, 6, 14, 14) : NSMakeRect(56, 15, 7, 7);
    self.dot.layer.cornerRadius = NSWidth(self.dot.frame) / 2;
    self.dot.toolTip = self.dot.accessibilityLabel = self.activity.stringValue;
    self.surface.menu = dot ? [self.options copy] : nil;
    self.name.frame = NSMakeRect(54, 28, 82, 17);
    self.activity.frame = NSMakeRect(66, 11, 68, 16);
    self.pet.frame = NSMakeRect(12, 12, 32, 32);
    self.pet.toolTip = self.pet.accessibilityLabel = state.expanded ? @"Collapse conversation" : @"Expand conversation";
    self.mic.frame = NSMakeRect(width - 111, 12, 32, 32);
    self.output.frame = NSMakeRect(width - 73, 12, 32, 32);
    self.more.frame = NSMakeRect(width - 38, 12, 32, 32);
    self.scroll.hidden = !state.showsMessages;
    if (!self.scroll.hidden && refreshMessages) {
        self.scroll.frame = NSMakeRect(15, 58, width - 30, height - 73);
        [self showMessages:state.lines preview:state.preview];
    }
}

- (void)fadeThen:(void (^)(void))completion {
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *animation) {
        animation.duration = 0.2;
        self.animator.alphaValue = 0;
    } completionHandler:completion];
}

- (void)renderPlayer:(NSDictionary *)view refreshMessages:(BOOL)refresh {
    for (NSMenuItem *item in self.options.itemArray) {
        if (item.separatorItem) continue;
        item.enabled = view != nil;
        item.state = [self.presentation selected:item.identifier] ? NSControlStateValueOn : NSControlStateValueOff;
    }
    if (!view) self.messages.stringValue = @"";
    if (![view[@"visible"] boolValue]) return;
    self.activity.stringValue = view[@"activity"];
    NSColor *color = @{@"Ready": NSColor.lightGrayColor, @"Listening": NSColor.systemGreenColor,
        @"Thinking": NSColor.systemOrangeColor, @"Speaking": NSColor.systemTealColor}[self.activity.stringValue];
    self.dot.layer.backgroundColor = color.CGColor;
    self.activity.textColor = NSColor.whiteColor;
    self.pet.contentTintColor = NSColor.systemTealColor;
    [self updateButton:self.mic device:@"microphone" icon:@"mic"];
    [self updateButton:self.output device:@"Hands output" icon:@"speaker"];
    [self layoutPlayer:refresh];
}
@end
