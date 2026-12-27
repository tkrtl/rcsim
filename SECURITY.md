# Security Policy

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on [tkrtl/rcsim](https://github.com/tkrtl/rcsim/security/advisories/new) instead of opening a public issue.

Include:
- Affected file(s) and commit SHA
- Minimal reproduction steps
- Potential impact (e.g., local web server, WebSocket bridge, ROS 2 node, or hardware UART)

## Supported Versions

Only the latest release on `main` (`v7.1.0+`) receives security fixes.

## Hardware Safety Note

Always test autonomous control changes in simulation first, keep the hardware dead-man watchdog enabled (`300 ms`), and verify the physical E-stop switch before running on a real 1:10 RC vehicle.
