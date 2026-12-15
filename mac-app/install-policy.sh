# Shared by the signed package's preinstall and postinstall scripts.
# The package supplies the destination, identity and handoff executable as literals.
check_destination() {
    local app="$1" free="$2" required="$3" identity="$4"
    case "$free" in
        ''|*[!0-9]*) echo 'Cannot check available storage. Check the startup disk and reopen Hands.pkg.' >&2; return 1 ;;
    esac
    if [ "$free" -lt "$required" ]; then
        echo "Free at least $(( (required - free + 1023) / 1024 )) MB on the startup disk and reopen Hands.pkg." >&2
        return 1
    fi
    if [ -L "$app" ] || { [ -e "$app" ] && ! /usr/bin/codesign --verify --strict -R "$identity" "$app"; }; then
        echo 'Move the existing Hands.app out of Applications, keep it as a backup, then reopen Hands.pkg. Your Hands data stays in your home folder.' >&2
        return 1
    fi
}

open_setup() {
    local uid="$1" app="$2" launch="$3"
    case "$uid" in
        ''|0|*[!0-9]*) echo 'Sign in and open Hands in Applications to continue setup.' >&2; return 1 ;;
    esac
    # [LAW:effects-at-boundaries] asuser selects the GUI session. sudo drops installer credentials.
    "$launch" asuser "$uid" /usr/bin/sudo -n -H -u "#$uid" /usr/bin/open "$app"
}
