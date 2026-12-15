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
            NSWindow *window = [guide valueForKey:@"window"];
            NSStatusItem *hand = [guide valueForKey:@"hand"];
            NSTextField *heading = [guide valueForKey:@"title"];
            NSTextField *detail = [guide valueForKey:@"detail"];
            NSString *label = hand ? hand.button.title : @"none";
            NSString *state = [NSString stringWithFormat:@"%@|%@|%@|%@", window.visible ? @"True" : @"False", label, heading.stringValue, detail.stringValue];
            writeObservation(root, @"seen", state);
            if ([[guide valueForKey:@"busy"] boolValue]) return;
            NSString *file = [root stringByAppendingPathComponent:@"action"];
            NSString *action = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:NULL];
            if (!action) return;
            if (![NSFileManager.defaultManager removeItemAtPath:file error:NULL]) abort();
            if ([action isEqualToString:@"close"]) [window performClose:nil];
            else if ([action isEqualToString:@"retry"]) [[guide valueForKey:@"action"] performClick:nil];
            else if ([action isEqualToString:@"quit"]) {
                NSInteger index = [hand.menu indexOfItemWithTitle:@"Quit Hands"];
                if (!hand || index < 0) abort();
                [hand.menu performActionForItemAtIndex:index];
            } else abort();
        }];
        [NSRunLoop.mainRunLoop addTimer:timer forMode:NSRunLoopCommonModes];
    });
}
