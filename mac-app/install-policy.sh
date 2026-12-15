# Installer supplies the volume, sealed version and publisher to both phases.
check_destination() {
    local free="$1" required="$2"
    case "$free" in
        ''|*[!0-9]*) echo 'Cannot check available storage. Check the startup disk and reopen Hands.pkg.' >&2; return 1 ;;
    esac
    if [ "$free" -lt "$required" ]; then
        echo "Free at least $(( (required - free + 1023) / 1024 )) MB on the startup disk and reopen Hands.pkg." >&2
        return 1
    fi
    replace_app check
}

replace_app() {
    "$scripts/replace" "$1" "$app" "$incoming" "$policy" "$format"
}

install_release() {
    local uid="$1" replacing=no
    case "$uid" in
        ''|0|*[!0-9]*) echo 'Sign in to your Mac and reopen Hands.pkg to finish installation.' >&2; return 1 ;;
    esac
    # Probe the staged interpreter in isolation. No account, permissions or local data are needed.
    /usr/bin/codesign --verify --strict --deep -R "=$policy" "$incoming" || return 1
    if ! join_session asuser "$uid" /usr/bin/sudo -n -H -u "#$uid" "$incoming/Contents/MacOS/Hands" --check-install "$build"; then
        echo 'The new Hands runtime could not start. Your installed app is unchanged.' >&2
        return 1
    fi
    if [ -d "$app" ]; then replacing=yes; fi
    replace_app install || return 1
    if open_setup "$uid" "$app"; then
        # Only a presented setup window retires the prior version.
        if [ "$replacing" = yes ]; then /bin/rm -rf "$incoming"; fi
    else
        if [ "$?" = 75 ]; then
            echo 'Could not confirm Hands has stopped. Quit Hands or restart the Mac, then reopen Hands.pkg.' >&2
            return 1
        fi
        if [ "$replacing" = yes ]; then
            replace_app restore || return 1
            echo 'The new app could not open. The previous Hands is back in Applications.' >&2
        else
            echo 'Open Hands in Applications to continue setup.' >&2
        fi
        return 1
    fi
}

open_setup() {
    local uid="$1" app="$2"
    case "$uid" in
        ''|0|*[!0-9]*) echo 'Sign in and open Hands in Applications to continue setup.' >&2; return 1 ;;
    esac
    # [LAW:effects-at-boundaries] asuser selects the GUI session. sudo drops installer credentials.
    join_session asuser "$uid" /usr/bin/sudo -n -H -u "#$uid" "$app/Contents/MacOS/Hands" --open-install
}
