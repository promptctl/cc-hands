// A driver for the test copy only. Every action targets this application's own controls.
#import <AppKit/AppKit.h>

static void writeObservation(NSString *root, NSString *key, NSString *value) {
    NSError *error = nil;
    if (![value writeToFile:[root stringByAppendingPathComponent:key] atomically:YES
                    encoding:NSUTF8StringEncoding error:&error]) {
        NSLog(@"Could not write observation: %@", error);
        abort();
    }
}

void Observe(const char *folder) {
    NSString *root = [NSString stringWithUTF8String:folder];
    dispatch_async(dispatch_get_main_queue(), ^{
        NSRunningApplication *running = NSRunningApplication.currentApplication;
        writeObservation(root, @"identity", [NSString stringWithFormat:@"%@ %d", running.bundleIdentifier, running.processIdentifier]);
        NSTimer *timer = [NSTimer timerWithTimeInterval:0.05 repeats:YES block:^(NSTimer *timer) {
            id guide = NSApp.delegate;
            if (![guide respondsToSelector:@selector(hand)]) return;
            NSStatusItem *hand = [guide valueForKey:@"hand"];
            NSTextField *heading = [guide valueForKey:@"title"];
            NSString *label = hand ? hand.button.title : @"none";
            NSWindow *window = [guide valueForKey:@"window"];
            NSString *mode = NSApp.activationPolicy == NSApplicationActivationPolicyRegular ? @"regular" :
                NSApp.activationPolicy == NSApplicationActivationPolicyAccessory ? @"accessory" : @"other";
            NSString *state = [NSString stringWithFormat:@"%@|%@|%@|%@", label, heading.stringValue,
                               window.visible ? @"visible" : @"hidden", mode];
            writeObservation(root, @"seen", state);
            NSString *file = [root stringByAppendingPathComponent:@"action"];
            NSString *action = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:NULL];
            if (!action) return;
            if (![NSFileManager.defaultManager removeItemAtPath:file error:NULL]) abort();
            if ([action isEqualToString:@"dismiss"]) {
                NSEvent *key = [NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint
                    modifierFlags:NSEventModifierFlagCommand timestamp:NSProcessInfo.processInfo.systemUptime
                    windowNumber:window.windowNumber context:nil characters:@"q" charactersIgnoringModifiers:@"q"
                    isARepeat:NO keyCode:12];
                if (![NSApp.mainMenu performKeyEquivalent:key]) abort();
            } else if ([action isEqualToString:@"quit"] || [action isEqualToString:@"reopen"]) {
                NSString *title = [action isEqualToString:@"quit"] ? @"Quit Hands" : @"Settings…";
                NSInteger index = [hand.menu indexOfItemWithTitle:title];
                if (!hand || index < 0) abort();
                [hand.menu performActionForItemAtIndex:index];
            } else abort();
        }];
        [NSRunLoop.mainRunLoop addTimer:timer forMode:NSRunLoopCommonModes];
    });
}
