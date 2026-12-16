# PyObjC ships no type stubs and loads its names lazily, so a static check cannot see them; this file is the only one
# that touches Quartz.
"""The event tap: Right Shift, and every other key, as macOS reports them from whichever app has focus.

A listen-only event tap: it sees keys and never holds one back, so Shift keeps working as Shift in every app. macOS
shows it keys only with the Input Monitoring grant, which belongs to the app running Hands; without the
grant no tap is made, so the grant is checked at the door (`granted`) and a tap that still cannot be made fails loudly.
"""

import threading
from collections.abc import Callable
from concurrent.futures import Future

import Quartz
from loguru import logger

from hands.clock import Clock
from hands.voice.talkkey import Side
from hands.voice.pushtotalk import (
    CommandPressed,
    CommandReleased,
    Instant,
    KeyEvent,
    OtherInput,
    Pressed,
    Released,
    TapInterrupted,
)

# kVK_RightShift. Its presses and releases arrive as flag changes, not key downs, as every modifier's do.
RIGHT_SHIFT = 60
LEFT_SHIFT = 56
LEFT_SHIFT_DOWN = 0x2
# NX_DEVICERSHIFTKEYMASK: set in an event's flags while Right Shift itself is down, whatever Left Shift is doing.
RIGHT_SHIFT_DOWN = 0x4
# kVK_RightCommand, which a triple tap of sets the desk listening for the wake word (`hands.voice.taps`).
RIGHT_COMMAND = 54
LEFT_COMMAND = 55
# NX_DEVICERCMDKEYMASK: set in an event's flags while Right Command itself is down.
RIGHT_COMMAND_DOWN = 0x10
# NX_DEVICELCMDKEYMASK: Left Command's own bit, down beside Right Command in a chord.
LEFT_COMMAND_DOWN = 0x8
# Declared, so the strict code that uses it sees an int.
FLAGS_CHANGED: int = Quartz.kCGEventFlagsChanged
# Set in Right Shift's flags when it goes down inside a chord (Cmd+Shift+4 begun with Cmd): Left Shift's own bit
# (NX_DEVICELSHIFTKEYMASK), Control, Option, Command, and fn. Right Shift alone is never any of them.
OTHER_MODIFIERS: int = (
    LEFT_SHIFT_DOWN
    | Quartz.kCGEventFlagMaskControl
    | Quartz.kCGEventFlagMaskAlternate
    | Quartz.kCGEventFlagMaskCommand
    | Quartz.kCGEventFlagMaskSecondaryFn
)
# Set in Right Command's flags when it goes down inside a chord: either Shift, Control, Option, Left Command, and fn.
# Alone, its flags hold its own bit and the Command mask, which it sets itself.
COMMAND_CHORD: int = (OTHER_MODIFIERS & ~Quartz.kCGEventFlagMaskCommand) | RIGHT_SHIFT_DOWN | LEFT_COMMAND_DOWN
# Everything else a hand can do while Right Shift is held, each of which makes it Shift: a key, a modifier, a click
# (shift-click extends a selection), a scroll (shift-scroll scrolls sideways).
WATCHED_KINDS: tuple[int, ...] = (
    Quartz.kCGEventKeyDown,
    Quartz.kCGEventFlagsChanged,
    Quartz.kCGEventLeftMouseDown,
    Quartz.kCGEventRightMouseDown,
    Quartz.kCGEventOtherMouseDown,
    Quartz.kCGEventScrollWheel,
)
# What macOS sends in place of an event when it has switched the tap off: after a callback it judged too slow, or at
# secure input. A key released meanwhile was never seen.
SWITCHED_OFF = (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput)


def granted() -> bool:
    """Whether macOS lets this process see keys typed in other apps."""
    return bool(Quartz.CGPreflightListenEventAccess())


def ask() -> None:
    """Put the app hands runs in on Input Monitoring's list in System Settings, and prompt for the grant once."""
    Quartz.CGRequestListenEventAccess()


def event_of(kind: int, keycode: int, flags: int, at: Instant, side: Side = Side.RIGHT) -> KeyEvent:
    """[LAW:single-enforcer] Convert physical modifiers to gestures here. Both sides share one hold policy."""
    if kind in SWITCHED_OFF:
        return TapInterrupted()
    if kind != FLAGS_CHANGED:
        return OtherInput()
    left = side == Side.LEFT
    if keycode == (LEFT_SHIFT if left else RIGHT_SHIFT):
        if not flags & (LEFT_SHIFT_DOWN if left else RIGHT_SHIFT_DOWN):
            return Released(at)
        chord = (OTHER_MODIFIERS & ~LEFT_SHIFT_DOWN) | RIGHT_SHIFT_DOWN if left else OTHER_MODIFIERS
        return OtherInput(shift_chord=True) if flags & chord else Pressed(at)
    if keycode == (LEFT_COMMAND if left else RIGHT_COMMAND):
        if not flags & (LEFT_COMMAND_DOWN if left else RIGHT_COMMAND_DOWN):
            return CommandReleased(at)
        chord = (COMMAND_CHORD & ~LEFT_COMMAND_DOWN) | RIGHT_COMMAND_DOWN if left else COMMAND_CHORD
        return OtherInput() if flags & chord else CommandPressed(at)
    return OtherInput()


def resume_after_interruption(
    kind: int,
    clock: Clock,
    heard: Callable[[KeyEvent], None],
    interrupted: Callable[[], None] | None,
) -> bool:
    """A running desk resumes after dropping the hold. Setup closes its invalid tap."""
    if interrupted is not None:
        interrupted()
        return False
    logger.warning("Keyboard monitoring was interrupted. Hold the talk key again to retry.")
    heard(event_of(kind, 0, 0, clock.now()))
    return True


def tap(
    clock: Clock, heard: Callable[[KeyEvent], None], *, interrupted: Callable[[], None] | None = None,
    side: Side = Side.RIGHT,
) -> Callable[[], None]:
    """Watch every key on a thread of its own, calling `heard` there with each; returns what stops the watch."""

    def callback(_proxy: object, kind: int, event: object, _refcon: object) -> object:
        if kind in SWITCHED_OFF:
            if not resume_after_interruption(kind, clock, heard, interrupted):
                return event
            Quartz.CGEventTapEnable(port, True)
        elif kind == FLAGS_CHANGED:
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            heard(event_of(kind, keycode, Quartz.CGEventGetFlags(event), clock.now(), side))
        else:
            heard(OtherInput())
        return event

    watched = 0
    for kind in WATCHED_KINDS:
        watched |= Quartz.CGEventMaskBit(kind)
    port = Quartz.CGEventTapCreate(
        Quartz.kCGSessionEventTap,
        Quartz.kCGHeadInsertEventTap,
        Quartz.kCGEventTapOptionListenOnly,
        watched,
        callback,
        None,
    )
    if port is None:
        raise RuntimeError(
            "macOS refused to let hands watch the keyboard: grant Input Monitoring to the app hands runs in"
        )
    source = Quartz.CFMachPortCreateRunLoopSource(None, port, 0)
    running: Future[object] = Future()

    def watch() -> None:
        run_loop = Quartz.CFRunLoopGetCurrent()
        Quartz.CFRunLoopAddSource(run_loop, source, Quartz.kCFRunLoopCommonModes)
        running.set_result(run_loop)
        Quartz.CFRunLoopRun()
        # [LAW:single-enforcer] the thread that runs the tap is the one that ends it, and only once its run loop has
        # stopped, so no callback can run after the watch is over.
        Quartz.CFMachPortInvalidate(port)

    watching = threading.Thread(target=watch, name="the event tap", daemon=True)
    watching.start()
    run_loop = running.result()

    def stop() -> None:
        # [LAW:no-ambient-temporal-coupling] the stop is handed to the tap's own run loop, which performs it whenever
        # it runs, even if that is only after this call: there is no flag to race and no window to miss.
        Quartz.CFRunLoopPerformBlock(run_loop, Quartz.kCFRunLoopCommonModes, lambda: Quartz.CFRunLoopStop(run_loop))
        Quartz.CFRunLoopWakeUp(run_loop)
        watching.join()

    return stop
