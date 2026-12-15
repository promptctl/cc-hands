# Operating the Hands phone address service

This is work for the release operator. A person installing Hands needs only
the app, a phone browser and ordinary Wi-Fi.

## What the service does

The Mac asks the [issuer](../scripts/phone_issuer.py) for an address when
someone requests a phone link. The order contains the current Ethernet
and Wi-Fi IPv4 addresses, a certificate signing request and whether the
Mac needs a certificate. The key stays on the Mac. The issuer publishes
a DNS A record set for those addresses. The certificate covers names
under the fingerprint of that installation's public key. Changing
networks changes the first label and avoids the old DNS cache entry.

The browser opens port 47616 directly on the Mac. It fetches the page,
wake files and session views there and exchanges the WebRTC offer there.
The browser and Mac exchange audio directly. The code carries a single-use
invitation in the URL fragment. It expires after five minutes. The page
removes it from the address bar and exchanges it with the Mac for access
in that tab. Requests to the Mac carry a bearer in the Authorization
header. The address service receives no pairing secret, speech,
transcript or terminal traffic.

## Deploy an isolated issuer

Use a dedicated delegated DNS zone, such as `connect.example.org`.
Point the zone apex at the HTTPS service. Provide authoritative DNS
that accepts RFC 2136 updates for A and TXT records in that zone. Allow
the issuer to reach that server and the ACME directory. Keep the DNS
credentials on the operator's host. The Mac needs no DNS credentials,
inbound internet port or additional software.

1. On a Linux operator host with systemd, Python 3.12 and Caddy, provision
   the `hands-phone` service user and a directory at `/opt/hands-phone`.
   Copy `scripts/phone_issuer.py`, `src/hands/voice/wifiname.py` and
   [deploy/phone](../deploy/phone) there with their directory layout.
   From that directory install the issuer dependencies in its own environment.

   ```sh
   python3.12 -m venv venv
   venv/bin/python -m pip install -r deploy/phone/requirements.txt
   ```

2. Copy `environment.example` and `dns.example.ini` to
   `/etc/hands-phone/environment` and `/etc/hands-phone/dns.ini`.
   Set the managed zone, operator email, ACME directory and DNS update
   server and key. Give the service user read access to the credentials
   with mode 0600. Use an authorized ACME account and review the provider's
   terms before starting issuance. Use staging first. Its certificates
   should fail ordinary browser verification.
3. Install [hands-phone.service](../deploy/phone/hands-phone.service)
   as a systemd unit and enable it. The worker listens on loopback port
   8041. Serve the [Caddyfile](../deploy/phone/Caddyfile) with
   `HANDS_PHONE_ZONE` set to the same fully qualified zone name. Give
   Caddy persistent storage and internet access on ports 80 and 443 for
   the operator endpoint's [automatic HTTPS](https://caddyserver.com/docs/automatic-https).
4. Exercise registration against a disposable Mac key. Observe an A
   update, then addition and removal of the ACME challenge TXT record.
   Confirm the returned chain covers the requested name and matches the
   Mac's key. Change addresses and check that only DNS changes. The
   [Certbot DNS plugin](https://certbot-dns-rfc2136.readthedocs.io/en/stable/)
   waits a minute for propagation by default.
5. Use a separate production state directory and production ACME directory
   for release. Keep staging and production accounts and chains separate.
   Check [issuance capacity](https://letsencrypt.org/docs/rate-limits/)
   against the expected number of new Macs. Set `HANDS_PHONE_ZONE` when
   running `scripts/build-mac-app.sh` so the signed bundle carries the
   operator's domain. Verify the actual candidate with fresh Safari and
   Chrome profiles. A successful loopback test cannot establish public
   trust or physical phone reachability.

## Plan for ongoing operation

The release operator pays for the domain, authoritative DNS updates,
a persistent host and its upkeep. Include the certificate provider’s
terms and issuance limits in the enrollment plan. Each new installation
needs its own certificate. A network move normally needs only a DNS
update. Calls and wake models use the Mac’s connection.

A planning example in US dollars uses a [.com domain](https://porkbun.com/tld/com)
at $11.81 a year and two [1 GiB hosts](https://www.digitalocean.com/pricing/droplets)
at $6 a month each. One runs the issuer and primary DNS with RFC 2136 updates.
The other serves secondary DNS. That comes to $155.81 per year before tax,
backups, monitoring or staff time. Budget operator hours at the actual
on-call rate. Replace this estimate with the operator's renewal prices,
coverage and capacity agreement before release.

[Let's Encrypt's published limits](https://letsencrypt.org/docs/rate-limits/)
include 50 new certificates per registered domain in seven days, with
one slot replenished about every 202 minutes. Multiple installation names
share that allowance. Count other services and the candidate probe, check
how renewals are classified and verify the actual remaining quota. A new
subdomain or account under the same registered domain cannot provide
independent capacity. If expected enrollment exceeds the allowance, arrange
a suitable limit or provider before opening downloads.

The issuer handles one registration at a time. A new certificate holds
that slot during DNS propagation, normally a minute with the supplied
settings. A second Mac can get a busy response even for a DNS update.
Check two simultaneous requests and a retry before opening enrollment.
Verify first use from a fresh Mac as well as reconnection on a Mac with
a valid certificate. The latter can work during an outage.

## Maintain and recover

Keep the issuer's state directory across upgrades. It holds the ACME
account, logs and the latest public chain per installation. Registration
on a new network refreshes the A records. The Mac requests a renewal on
the next phone setup during the final third of certificate life. The
issuer reuses a current chain on retries. A busy issuer returns 429 while
Certbot is using the account. Retry after issuance finishes. Check logs
for DNS failures, CA quota or propagation problems if requests fail.

When restoring the service, verify HTTPS at the zone apex, check the
authoritative DNS update path and try again from the hand. Confirm that
an existing, valid address can still open locally while the operator
endpoint is offline. A new address or an expired certificate needs
service recovery. Wait for a valid address before distributing a code.

The Mac checks that DNS and TLS lead back to this run. If a phone cannot
open the page, wake the Mac, put both devices on the same Wi-Fi and
request a fresh code. Some routers block private IP answers or isolate
clients. Try another ordinary network. Leave browser trust settings alone.
A network move can change the phone's site origin and the browser may ask
again for microphone permission.

## Notes for the separate security design

A DNS reader who knows the name can see private LAN addresses. Public
certificate records can expose the stable installation label. The DNS
operator can observe changes. Anyone able to reach the public issuer
could use up its issuance allowance. Account for those exposures and the
lifetime of obsolete DNS records before opening enrollment broadly.
A screen recording of a visible code, a saved terminal link or a camera
history entry can give its reader the unused invitation. A browser
diagnostic export that includes authorization headers can expose the
paired tab’s access until disconnect or Quit.
