// The hand owns one nonactivating panel. The service decides what to show and when.
#import <AppKit/AppKit.h>
#import "player-presentation.h"

@interface HandsPlayerButton : NSButton
@end

@implementation HandsPlayerButton
- (BOOL)acceptsFirstMouse:(NSEvent *)event { return YES; }
// Labels inside a session row are part of the same click target.
- (NSView *)hitTest:(NSPoint)point { return [super hitTest:point] ? self : nil; }
@end

@interface HandsSessionList : NSView
@end

@implementation HandsSessionList
- (BOOL)isFlipped { return YES; }
@end

@interface HandsPlayer : NSPanel <PlayerSurface>
@property (strong) PlayerPresentation *presentation;
@property (strong) NSMenu *options;
@property (strong) NSVisualEffectView *surface;
@property (strong) NSView *dot;
@property (strong) NSTextField *name;
@property (strong) NSTextField *activity;
@property (strong) NSButton *pet;
@property (strong) NSButton *sessions;
@property (strong) NSArray<NSButton *> *tabs;
@property (strong) NSButton *collapse;
@property (strong) NSTextField *current;
@property (strong) NSButton *clearFocus;
@property (strong) HandsSessionList *rows;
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
        _sessions = [self button:@"sessions" action:@selector(command:)];
        _sessions.image = [NSImage imageWithSystemSymbolName:@"rectangle.stack" accessibilityDescription:nil];
        _sessions.toolTip = _sessions.accessibilityLabel = @"Choose a session for new prompts";
        _collapse = [self button:@"collapse" action:@selector(command:)];
        _collapse.image = [NSImage imageWithSystemSymbolName:@"chevron.down" accessibilityDescription:nil];
        _collapse.toolTip = _collapse.accessibilityLabel = @"Collapse Mini Player";
        _collapse.layer.backgroundColor = NSColor.clearColor.CGColor;
        _collapse.contentTintColor = NSColor.whiteColor;
        _current = [NSTextField labelWithString:@""];
        _current.font = [NSFont systemFontOfSize:12 weight:NSFontWeightMedium];
        _current.lineBreakMode = NSLineBreakByTruncatingMiddle;
        _clearFocus = [self textButton:@"Clear" command:nil];
        _clearFocus.toolTip = _clearFocus.accessibilityLabel = @"Clear session selection";
        _rows = [HandsSessionList new];
        _rows.autoresizingMask = NSViewWidthSizable;
        NSMutableArray *tabs = [NSMutableArray new];
        for (NSString *panel in PlayerPresentation.panels) {
            NSButton *tab = [self textButton:panel.capitalizedString command:panel];
            [tabs addObject:tab];
            [_surface addSubview:tab];
        }
        _tabs = [tabs copy];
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
        for (NSView *view in @[_dot, _name, _activity, _pet, _sessions, _mic, _output, _more,
                _scroll, _current, _clearFocus, _collapse])
            [_surface addSubview:view];

        _options = [[NSMenu alloc] initWithTitle:@"Mini Player"];
        _options.autoenablesItems = NO;
        NSMutableArray *entries = [@[@[@"show", @"Show"], @[@"hide", @"Hide"], @[],
                @[@"auto", @"Auto"], @[@"stay", @"Stay Visible"], @[],
                @[@"dot", @"Dot"], @[@"small", @"Small"], @[@"medium", @"Medium"], @[@"large", @"Large"],
                @[]] mutableCopy];
        for (NSButton *tab in _tabs) [entries addObject:@[tab.identifier, tab.title]];
        [entries addObject:@[@"collapse", @"Collapse"]];
        for (NSArray *entry in entries) {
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

- (NSButton *)textButton:(NSString *)title command:(NSString *)command {
    NSButton *button = [self button:command action:@selector(command:)];
    button.imagePosition = NSNoImage;
    button.title = title;
    button.font = [NSFont systemFontOfSize:12 weight:NSFontWeightSemibold];
    button.layer.cornerRadius = 9;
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
    NSRect visible = self.scroll.documentVisibleRect;
    CGFloat oldHeight = NSHeight(self.messages.frame);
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
    if (!text.length) [text appendAttributedString:[[NSAttributedString alloc] initWithString:self.presentation.emptyMessage
        attributes:@{NSForegroundColorAttributeName:NSColor.secondaryLabelColor}]];
    self.messages.maximumNumberOfLines = preview ? 3 : 0;
    self.messages.lineBreakMode = preview ? NSLineBreakByTruncatingTail : NSLineBreakByWordWrapping;
    self.messages.cell.truncatesLastVisibleLine = preview;
    self.messages.attributedStringValue = text;
    self.scroll.hasVerticalScroller = !preview;
    if (self.scroll.documentView != self.messages) self.scroll.documentView = self.messages;
    CGFloat width = self.scroll.contentSize.width;
    self.messages.preferredMaxLayoutWidth = width;
    CGFloat height = preview ? self.scroll.contentSize.height : ceil(self.messages.fittingSize.height);
    self.messages.frame = NSMakeRect(0, 0, width, height);
    CGFloat top = [self.presentation messageOffset:visible oldHeight:oldHeight newHeight:height];
    [self.messages scrollPoint:NSMakePoint(0, top)];
}

- (void)showSessions {
    PlayerPresentation *state = self.presentation;
    self.current.stringValue = self.current.toolTip = state.pickerHeading;
    self.current.textColor = state.selectionError ? NSColor.systemOrangeColor : NSColor.systemTealColor;
    self.clearFocus.identifier = state.clearAction;
    CGFloat top = state.resetScroll ? 0 : NSMinY(self.scroll.documentVisibleRect);
    self.scroll.hasVerticalScroller = YES;
    if (self.scroll.documentView != self.rows) self.scroll.documentView = self.rows;
    for (NSView *view in self.rows.subviews.copy) [view removeFromSuperview];
    NSArray *options = state.picker[@"options"];
    const CGFloat pitch = 50;
    NSSize viewport = self.scroll.contentSize;
    self.rows.frame = NSMakeRect(0, 0, viewport.width, MAX(viewport.height, options.count * pitch));
    if (!options.count) {
        NSTextField *empty = [NSTextField labelWithString:state.emptyMessage];
        empty.textColor = NSColor.secondaryLabelColor;
        empty.frame = NSMakeRect(6, 8, viewport.width - 12, 20);
        [self.rows addSubview:empty];
    }
    CGFloat y = 0;
    for (NSDictionary *option in options) {
        BOOL selected = [option[@"selected"] boolValue];
        NSButton *row = [self button:option[@"action"] action:@selector(command:)];
        row.frame = NSMakeRect(0, y, viewport.width, pitch - 4);
        row.autoresizingMask = NSViewWidthSizable;
        row.layer.cornerRadius = 10;
        row.layer.backgroundColor = selected ? [NSColor.systemTealColor colorWithAlphaComponent:0.19].CGColor :
            [NSColor colorWithWhite:1 alpha:0.065].CGColor;
        NSTextField *name = [NSTextField labelWithString:option[@"label"]];
        name.font = [NSFont systemFontOfSize:13 weight:NSFontWeightSemibold];
        name.lineBreakMode = NSLineBreakByTruncatingMiddle;
        name.frame = NSMakeRect(12, row.flipped ? 5 : 23, viewport.width - 46, 18);
        NSString *detail = [NSString stringWithFormat:@"%@  ·  %@", option[@"agent"], option[@"state"]];
        NSTextField *description = [NSTextField labelWithString:detail];
        description.font = [NSFont systemFontOfSize:11];
        description.textColor = NSColor.secondaryLabelColor;
        description.lineBreakMode = NSLineBreakByTruncatingTail;
        description.frame = NSMakeRect(12, row.flipped ? 25 : 5, viewport.width - 46, 16);
        name.autoresizingMask = description.autoresizingMask = NSViewWidthSizable;
        [row addSubview:name];
        [row addSubview:description];
        if (selected) {
            NSTextField *check = [NSTextField labelWithString:@"✓"];
            check.font = [NSFont systemFontOfSize:15 weight:NSFontWeightBold];
            check.textColor = NSColor.systemTealColor;
            check.frame = NSMakeRect(viewport.width - 28, 13, 20, 20);
            check.autoresizingMask = NSViewMinXMargin;
            [row addSubview:check];
        }
        row.accessibilityLabel = row.toolTip = [NSString stringWithFormat:@"%@%@, %@",
            selected ? @"Selected, " : @"", name.stringValue, detail];
        [self.rows addSubview:row];
        y += pitch;
    }
    [self.rows scrollPoint:NSMakePoint(0, top)];
}

- (void)layoutPanels:(NSSize)size refresh:(BOOL)refresh {
    PlayerPresentation *state = self.presentation;
    CGFloat width = size.width, height = size.height;
    CGFloat step = floor((width - 60) / self.tabs.count);
    CGFloat x = 12;
    for (NSButton *tab in self.tabs) {
        tab.hidden = !state.expanded;
        tab.frame = NSMakeRect(x, height - 42, step - 2, 30);
        BOOL selected = [state selected:tab.identifier];
        tab.layer.backgroundColor = [NSColor colorWithWhite:1 alpha:selected ? 0.17 : 0].CGColor;
        tab.accessibilityLabel = selected ? [tab.title stringByAppendingString:@", selected"] : tab.title;
        x += step;
    }
    self.collapse.hidden = !state.expanded;
    self.collapse.frame = NSMakeRect(width - 44, height - 43, 32, 32);
    self.current.hidden = !state.picker;
    self.clearFocus.hidden = !state.clearAction;
    self.current.frame = NSMakeRect(18, height - 73, width - (state.clearAction ? 96 : 36), 18);
    self.clearFocus.frame = NSMakeRect(width - 68, height - 76, 52, 24);
    self.scroll.hidden = !state.showsMessages && !state.picker;
    if (!self.scroll.hidden && refresh) {
        self.scroll.frame = [state contentFrame:size];
        if (state.picker) [self showSessions];
        else [self showMessages:state.lines preview:state.preview];
    }
}

- (void)layoutPlayer:(BOOL)refresh {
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
    self.surface.layer.cornerRadius = (state.expanded || state.showsMessages) ? 20 : height / 2;
    for (NSView *view in @[self.name, self.activity, self.pet, self.mic, self.output, self.more]) view.hidden = dot;
    self.dot.frame = dot ? NSMakeRect(6, 6, 14, 14) : NSMakeRect(56, 15, 7, 7);
    self.dot.layer.cornerRadius = NSWidth(self.dot.frame) / 2;
    self.dot.toolTip = self.dot.accessibilityLabel = self.activity.stringValue;
    self.surface.menu = dot ? [self.options copy] : nil;
    self.name.frame = NSMakeRect(54, 28, 82, 17);
    self.activity.frame = NSMakeRect(66, 11, 68, 16);
    self.pet.frame = NSMakeRect(12, 12, 32, 32);
    self.pet.toolTip = self.pet.accessibilityLabel = state.expanded ? @"Collapse Mini Player" : @"Expand conversation";
    self.sessions.hidden = dot || state.expanded;
    self.sessions.frame = NSMakeRect(width - 149, 12, 32, 32);
    self.sessions.contentTintColor = NSColor.whiteColor;
    self.mic.frame = NSMakeRect(width - 111, 12, 32, 32);
    self.output.frame = NSMakeRect(width - 73, 12, 32, 32);
    self.more.frame = NSMakeRect(width - 38, 12, 32, 32);
    [self layoutPanels:player.size refresh:refresh];
}

- (void)fadeThen:(void (^)(void))completion {
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *animation) {
        animation.duration = 0.2;
        self.animator.alphaValue = 0;
    } completionHandler:completion];
}

- (void)renderPlayer:(NSDictionary *)view refreshContent:(BOOL)refresh {
    for (NSMenuItem *item in self.options.itemArray) {
        if (item.separatorItem) continue;
        item.enabled = view != nil && (![item.identifier isEqual:@"collapse"] || self.presentation.expanded);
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
