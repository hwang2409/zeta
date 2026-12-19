# third-party notices: ZetaComputer helper

Every piece below was ported (rewritten in Swift from the upstream logic or table) unless it
says copied. Only MIT or Apache-2.0 sources are used. cua code is taken only from files with
an MIT SPDX header; nothing from its FSL or AGPL parts.

| upstream path @ revision | zeta file | license | copyright | how |
| --- | --- | --- | --- | --- |
| `trycua/cua` `libs/cua-driver/rust/crates/cua-driver-core/src/security_prompt.rs` @ `6c50ffff1855` (`MACOS_PROMPT_OWNERS`, `MACOS_NOTIFICATION_CENTER`) | `Sources/ZetaComputerCore/HardDeny.swift` (`promptOwners`) | MIT (file SPDX header) | Copyright (c) 2026 Cua AI, Inc. | ported: owner table (bundle id + executable name) |
| `openclaw/Peekaboo` `Core/PeekabooAutomationKit/Sources/PeekabooAutomationKit/Services/UI/WindowRoutedApplicationClassifier.swift` @ `dc8761e1885d` (`chromiumBundlePrefixes`) | `Sources/ZetaComputerCore/Input.swift` (`Transport.chromiumPrefixes`) | MIT | Copyright (c) 2025 Peter Steinberger | ported: prefix table and prefix match |

design references, no code taken: cua `platform-macos/src/focus_steal.rs`, `focus_guard.rs`,
`input/mouse.rs`, `skylight.rs` (self-activation cases, pid-routed delivery, key-window
records) and Peekaboo `WindowRoutedPointerDriver.swift`, `BackgroundInputDriver.swift`
(window-local stamping, release after an interrupted down, secure-field refusal).

zeta's own archived helper (`origin/feature/computer-use` `65e49c721`
`helpers/macos-computer/`) supplied the key-code table and the release-to-original-owner
rule; it is zeta code, not third-party.

## MIT License (trycua/cua)

Copyright (c) 2025 Cua AI, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## MIT License (openclaw/Peekaboo)

Copyright (c) 2025 Peter Steinberger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
