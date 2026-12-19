# CropAI UI revamp: inventory and migration plan

Phase 0 output. No application code was changed. Line numbers refer to the files as backed up in `frontend/_backup_pre_revamp/` on branch `ui-revamp`.

Shorthand: **D** = `dashboard.html` (6,031 lines), **I** = `index.html` (415), **L** = `login.html` (1,065), **P** = `pricing.html` (550). `D:2437` means `dashboard.html` line 2437.

---

## 0. Status, corrections to the brief, and open decisions

### 0.1 Done

| Item | Result |
|---|---|
| Backup | 4 files copied to `frontend/_backup_pre_revamp/`. SHA-256 of every copy matches its original. |
| Branch | `ui-revamp` created from `main` and checked out. |
| Commit | None made. |

**The branch alone does not protect the frontend.** All four HTML pages are untracked in git, so git has no earlier version to restore. Until they are committed, `_backup_pre_revamp/` is the only way back. `api/main.py`, `.gitignore` and `models/test_report.json` also carried uncommitted changes before this phase; they were left as they were.

### 0.2 Where the code differs from the brief

| Brief says | Code says |
|---|---|
| Password hashing is already in place | It is not active. `hash_password` and `check_password` exist in `api/security.py:65,75` but nothing calls them. `api/database.py:159` compares the stored value directly, and the browser sends base64 (`L:657`, `L:761`), which is encoding, not hashing. Only `get_setting` is imported from `security.py`. |
| Env secrets are in place | Confirmed for MongoDB (`api/database.py:18`) and Gemini (`/api/chat` in `api/main.py:448`). |
| Leaf scan upload is a dashboard section | It is a separate page, `index.html`. The sidebar item runs `goToScan()` (`D:533`, `D:2471`), which leaves the dashboard. |
| Delete history item | Does not exist. Only "Clear All" exists. |
| Clear chat | Does not exist. |
| 8-language i18n | Covers 36 elements, all on the dashboard. The other three pages have none. See 2.3. |

### 0.3 Figma

The Figma MCP server is connected, but `get_design_context` and `get_screenshot` both refused with "You've reached the Figma MCP tool call limit on the Starter plan". `get_variable_defs` on Foundations (2:210) returned `{}`, meaning no Figma variables came back for that node. **No design has been viewed, and nothing below is based on it.** Phase 1 has to supply the token spec, as the brief allows.

### 0.4 Decisions needed

| # | Question | Recommendation |
|---|---|---|
| 1 | Add "delete one history item" and "clear chat"? Both are new features, outside "look and interaction only". | Leave out, unless the Figma screens show them. |
| 2 | Delete Account uses two confirms plus typing DELETE. Replace all of it with a hold? | Hold, and keep the typed DELETE as an inline field. |
| 3 | Should "Clear All" on Drone Scan get a hold? It has no confirmation today. | Yes, but only once results exist. |
| 4 | The accent colour, font size and density settings have no visible effect today (2.4). Should the new tokens make them work? | Wire up accent and font size. Confirm density later. |
| 5 | Translate new interface words ("Hold to confirm", "Saving") into 8 languages? | Yes, as new keys. Existing keys stay untouched. |

---

## 1. Page inventory

### 1.1 `dashboard.html`

**Structure:** CSS `D:10-520`, markup `D:522-1960`, one inline script `D:1962-6028`.
**External scripts:** Chart.js from jsdelivr with no version pinned (`D:7`), Leaflet 1.9.4 (`D:8-9`).

| Section id | Lines | Contents | Loader |
|---|---|---|---|
| Sidebar, user card | 525-556 | 12 menu items, avatar, Pro status, logout | `updateProStatus` 2310 |
| Top bar | 562-585 | `pageTitle`, bell, `notifPanel`, greeting | `loadNotifications` 5746 |
| `dashboard` | 588-659 | 4 stat cards, weather tile, soil chart, recent detections | 2572, 2597, 3236 |
| `drone` (Pro) | 662-762 | Upload area, stats, progress, thumbnails, heatmap, results table | `initDroneScan` 4794 |
| `forecast` (Pro) | 765-831 | 3 summary cards, 7 day cards, alerts, recommendations, 2 charts | `loadForecast` 5144 |
| `outbreakmap` | 834-906 | 4 stats, 3 filters, Leaflet map, top regions | `loadOutbreakMap` 4302 |
| `analytics` (Pro) | 909-978 | Refresh banner, 4 big stats, 4 charts | `loadAnalytics` 4576 |
| `weather` | 981-998 | City search with suggestions, current, 7 days, advice | `loadWeatherSection` 2678 |
| `soil` | 1001-1036 | 4 stats, chart, advice | `loadSoilSection` 2863 |
| `finance` | 1039-1091 | PAN form, intro card, recommendations (simulated) | `checkCibil` 2897 |
| `prescription` | 1094-1109 | Cards built from history | `loadPrescriptions` 3202 |
| `history` | 1112-1128 | Rows, Clear All | `loadHistory` 3175 |
| `settings` | 1131-1920 | 10 panels, ids `panel-*` | `loadSettings` 3838 |
| Chat | 1925-1957 | `chatBtn`, `chatWindow`, outside `<main>` | `toggleChat` 3260 |

**Functions that touch the DOM**

| Area | Functions (line) |
|---|---|
| i18n, nav | `setLanguage` 2138, `applyLanguage` 2145, `showSection` 2437, `goToScan` 2471, `logout` 2475 |
| Pro | `checkProAndOpen` 2212, `showProUpgradeModal` 2230, `closeProUpgradeModal` 2288, `updateProFeatureLocks` 2294, `updateProStatus` 2310 |
| Weather, soil | `loadDashboardWeather` 2572, `loadDashboardSoil` 2597, `loadWeatherSection` 2678, `searchWeather` 2684, `showSuggestions` 2704, `selectSuggestion` 2754, `handleKey` 2770, `updateActiveSuggestion` 2794, `renderWeatherSection` 2812, `loadSoilSection` 2863 |
| Finance | `checkCibil` 2897, `showFinanceRecommendations` 2957 |
| History | `loadHistory` 3175, `loadPrescriptions` 3202, `clearHistory` 3228, `loadDashRecent` 3236 |
| Chat (restyle only) | `toggleChat` 3260, `addMsg` 3569, `showTyping` 3578, `hideTyping` 3588, `sendMsg` 3728, `askBot` 3804, `toggleSuggestionsVisibility` 4094 |
| Settings | `showSettingsPanel` 3811, `showToast` 3818, `loadSettings` 3838, `saveProfile` 3914, `checkNewPwdStrength` 3938, `changePassword` 3961, `setTheme` 3984, `applyTheme` 3990, `setAccentColor` 4004, `applyFontSize` 4017, `toggleAllNotif` 4022, `toggleChip` 4027, `saveFarming` 4031, `exportData` 4043, `clearHistoryFromSettings` 4065, `resetSettings` 4073, `deleteAccount` 4080 |
| Map | `loadOutbreakMap` 4302, `refreshMapData` 4419, `renderMapMarkers` 4449, `filterMap` 4494, `updateMapStats` 4528, `updateTopRegions` 4546 |
| Analytics | `loadAnalytics` 4576, `refreshAnalytics` 4658, `renderDiseaseChart` 4663, `renderPlantChart` 4693, `renderTrendChart` 4720, `renderHealthChart` 4764 |
| Drone | `initDroneScan` 4794, `addDroneFiles` 4820, `renderDroneThumbnails` 4846, `processDroneImages` 4871, `showFinalResults` 4977, `renderFieldHeatmap` 4986, `renderResultsTable` 5028, `downloadDroneReport` 5050, `resetDroneScan` 5128 |
| Forecast | `loadForecast` 5144, `renderForecast` 5235, `generateAlerts` 5281, `generateRecommendations` 5328, `renderForecastCharts` 5374 |
| Voice | `toggleVoiceInput` 5517, `stopVoiceInput` 5589, `sendMsgWithVoice` 5601, `toggleSpeaker` 5673 |
| Notifications | `addNotification` 5874, `showAlertToast` 5909, `renderNotifications` 5929, `updateBadge` 5965, `toggleNotificationPanel` 5976, `markNotifRead` 5981, `markAllRead` 5989 |

**Page-level listeners:** two `document` click handlers (close suggestions `D:2806`, close notifications `D:5998`), two `window` load handlers (`D:4135`, `D:6014`), a 60-second Pro refresh (`D:2419`), and activity listeners for auto-logout (`D:4109`).

### 1.2 `index.html` (Leaf Scan)

CSS 7-78, markup 80-146, script 147-412. No external libraries, no i18n, no dark theme.

- **Sidebar (87-95):** 7 items. It lacks Drone, Forecast, Map, Analytics, Settings and Logout.
- **Functions:** `goToDashboard` 154, `previewImage` 169, drag and drop 186-196, `detect` 198, `getUserSettings` 280, `showResult` 285, `saveToHistory` 324.
- **Result:** `#result` (126) gets its whole `className` replaced with `result show healthy` or `result show diseased` (291). Any extra class on it is lost.

### 1.3 `login.html`

CSS 14-140, markup 142-353, script 354-1063. Loads Google Identity (9) and EmailJS (12). No i18n.

- **Forms:** `loginSection` and `signupSection`, switched by `switchTab` 566.
- **Forgot password:** `forgotModal` (270) with four steps, `forgotStep1` to `forgotStep4`.
- **Functions:** `initGoogleSignIn` 392, `signInWithGoogle` 412, `showGoogleButton` 430, `handleGoogleResponse` 462, `showToast` 559, `togglePassword` 581, `checkPasswordStrength` 587, `checkEmailAvailability` 609, `doLogin` 632, `doSignup` 739, `signInWithApple` 839, `openForgotPassword` 891, `closeForgotPassword` 897, `showForgotStep` 907, `goBackStep` 914, `sendOTP` 916, `setupOTPInputs` 978, `verifyOTP` 999, `resendOTP` 1010, `resetPassword` 1044.

### 1.4 `pricing.html`

CSS 7-134, markup 137-390, script 395-547. No external libraries, no i18n.

- **Blocks:** billing toggle 156, three plans 162-254, trust stats 257, FAQ 277, `paymentModal` 309, `successModal` 369.
- **Functions:** `setBilling` 406, `continueWithFree` 427, `upgradeToPro` 439, `closePayment` 461, `selectPayment` 465, `processPayment` 471 (simulated, 2 s timer), `contactSales` 515, `toggleFAQ` 529.

---

## 2. How the pages work

### 2.1 Navigation

- `showSection(name, btn)` (`D:2437`) toggles `.active` on `.section` and `.menu-item`. Sections are shown with `display:none/block` (`D:46-47`), so they cannot cross-fade without an added enter animation.
- **Deep links depend on the text of `onclick`.** Leaf Scan stores `cropai_section`. On load, the dashboard finds the `.menu-item` whose `onclick` contains `'name'` and clicks it (`D:4184-4194`). Moving these handlers to `addEventListener` would silently break the links.
- "View All" (`D:650`) finds its menu item with `[onclick*=history]`, which returns the first match in the page. The sidebar must stay ahead of any other element whose `onclick` contains "history".

### 2.2 Data and endpoints

| Call | Where | Loading state today |
|---|---|---|
| `POST /predict` | `I:216`, `D:4907` (drone) | Button text; drone has a real progress bar |
| `POST /api/predictions/save` | `I:331` | None (background) |
| `GET /api/predictions/outbreak` | `D:4323`, `D:4424`, `D:4585` | Toast only |
| `GET /api/statistics` | `D:4598` | Toast only |
| `POST /api/chat` | `D:3675` | Typing dots |
| `GET /health`, `POST /api/users/login`, `signup`, `google-signin` | `L:625`, `L:652`, `L:774`, `L:507` | Button spinner; none for Google |
| Open-Meteo weather, forecast | `D:2501`, `D:5155` | `.loader` block |
| Open-Meteo soil archive | `D:2514` | None |
| Open-Meteo geocoding | `D:2489`, `D:2723` | `.loader` / suggestions loader |
| EmailJS | `L:950` (`sendOTP`), `L:1021` (`resendOTP`) | Toast only |

The base URL `http://localhost:8000` is hardcoded in every file.

**Browser storage keys (must not change):** local `cropai_users`, `cropai_remember_email`, `cropai_notifications_<email>`, `cropai_sales_inquiries`; session `cropai_loggedIn`, `cropai_email`, `cropai_name`, `cropai_current_user`, `cropai_section`.

**History, prescriptions, recent detections and settings are read from browser storage, not the server.** They load instantly.

### 2.3 i18n

- `translations` (`D:1969-2134`) holds en, hi, kn, te, ta, mr, bn, gu.
- `applyLanguage` (`D:2145`) sets `textContent` on every `[data-i18n]` element. **This deletes any child element**, so icons must sit beside the translated element, never inside it.
- It also rebuilds `.greeting` with `innerHTML` (`D:2162-2167`), which wipes anything added there.
- Translated today: sidebar, page title, dashboard stats, settings navigation, and the language and theme rows. Everything else is English.
- English has 48 keys; each other language has 40. All seven lack `menu_` and `page_` for `outbreakmap`, `analytics`, `drone` and `forecast`.

### 2.4 Settings that are saved but have no effect

| Setting | Finding |
|---|---|
| Accent colour | Sets `--accent-1` and `--accent-2` (`D:4004`). No CSS uses `var(--…)`. |
| Font size | Sets a size on `body` (`D:4017`), but components use fixed px sizes. |
| Density, image quality, currency, bank, tenure, Show CIBIL, bot personality, bot avatar, auto-open chat, profile visibility, analytics sharing, all notification toggles | Only read back by `loadSettings`. |

### 2.5 Map and charts

- **Map:** Leaflet 1.9.4 with OpenStreetMap tiles and `L.circleMarker` points, each with a popup (`D:4310-4491`). Severity colours are hardcoded at `D:4455`. There is no `invalidateSize()` call anywhere.
- **Charts:** 8 Chart.js instances, all with hardcoded colours: `dashSoilChart` 2626, `soilChart` 2893, `diseaseChart` 4673, `plantChart` 4703, `trendChart` 4739, `healthChart` 4773, `forecastTempChart` 5385, `forecastRiskChart` 5417.

---

## 3. Hold to Confirm: destructive or irreversible actions

| # | Action | Button | Handler | Confirmation today | What is lost |
|---|---|---|---|---|---|
| H1 | Log out | `.logout-btn` `D:554` | `logout()` 2475 | `confirm` 2476 | Session only |
| H2 | Clear all history (History page) | `D:1119`, no id | `clearHistory()` 3228 | `confirm` 3229 | Browser history. Server copies remain. |
| H3 | Clear history (Settings) | `D:1810`, no id | `clearHistoryFromSettings()` 4065 | `confirm` 4066 | Same as H2 |
| H4 | Reset all settings | `D:1822`, no id | `resetSettings()` 4073 | `confirm` 4074 | All settings, including location and farm details |
| H5 | Delete account | `.btn-red` `D:1831` | `deleteAccount()` 4080 | 2 `confirm` + `prompt` 4081-4083, then `alert` 4090 | Browser account only. The server account is not deleted. |
| H6 | Clear drone scan | `D:720`, no id | `resetDroneScan()` 5128 | None | Unsaved scan results (decision 3) |

**Not destructive enough for a hold:** Profile "Reset" (`D:1226`, reloads saved values and drops unsaved edits), "Mark all read" (`D:574`).
**Not buttons:** auto-logout after inactivity (`D:4113-4121`), and selecting new drone files, which silently replaces the previous batch (`D:4827`).
**Do not exist:** delete one history item, clear chat.

**Implementation rule.** The `confirm()` calls sit inside the handlers, so a hold on top would ask twice. Change each guard so the native dialog is skipped only after a completed hold, for example `if(!heldOk && !confirm('…')) return;`. If the new script fails to load, the old dialog still protects the action. Do not delete the `confirm()` outright, and do not override `window.confirm`. A short click must be stopped before the inline `onclick` runs, and the hold must also work with Enter and Space.

---

## 4. Button-to-Progress: upload, save and delete buttons

| # | Button | Handler | Real progress available? | Notes |
|---|---|---|---|---|
| B1 | `detectBtn` `I:122` | `detect()` 198 | No, waiting state only (30 s timeout) | Handler overwrites `textContent` (206, 277) |
| B2 | `processBtn` `D:718` | `processDroneImages()` 4871 | **Yes**, n of total | Overwrites `textContent`, then hides the button |
| B3 | `loginBtn` `L:217` | `doLogin()` 632 | Waiting only | Replaces `innerHTML`; resets in 4 places (686, 704, 713, 734) |
| B4 | `signupBtn` `L:264` | `doSignup()` 739 | Waiting only | Same pattern |
| B5 | Send OTP `L:285` | `sendOTP()` 916 | Waiting only | Never disabled today, so double clicks send two emails |
| B6 | Reset Password `L:337` | `resetPassword()` 1044 | Instant | |
| B7 | `payBtn` `P:356` | `processPayment()` 471 | Simulated 2 s | See risk R8 |
| B8 | Save profile `D:1225` | `saveProfile()` 3914 | Instant | |
| B9 | Update password `D:1270` | `changePassword()` 3961 | Instant | Must not show success on a validation error |
| B10 | Save farming `D:1553` | `saveFarming()` 4031 | Instant | |
| B11 | Export data `D:1800` | `exportData()` 4043 | Instant | |
| B12 | Download report `D:719` | `downloadDroneReport()` 5050 | Instant | |
| B13 | Refresh map `D:882` | `refreshMapData()` 4419 | Waiting only | Optional |
| B14 | Refresh analytics `D:920` | `refreshAnalytics()` 4658 | Waiting only | Optional |

Deletes H2 to H5 use Hold to Confirm, with a brief "done" state afterwards.

**Implementation rule.** Handlers rewrite the button's contents, so any child element added for the progress fill will be deleted. Draw the fill with `::before`/`::after` or on a wrapper. For instant saves, go straight to "Saved" instead of showing a fake bar. Handlers return nothing about success, so success must be signalled from the success branch itself.

---

## 5. Skeleton Handoff: async regions

| # | Region | Loader | Today | Needs |
|---|---|---|---|---|
| S1 | `dashWeatherContent` `D:627` | 2572 | `.loader` text | Weather skeleton |
| S2 | `dashSoilChart` `D:641` | 2597 | Blank canvas | Chart skeleton |
| S3 | `weatherContent` `D:994` | 2684, 2812 | `.loader` text | Current + 7 tiles; also on every search |
| S4 | `soilStats`, `soilChart`, `soilAdvice` `D:1009-1034` | 2863 | `--` and blank | Stats, chart, advice |
| S5 | `forecastDays` `D:799` and summary cards `D:778-790` | 5144 | Spinner and `--` | 7 cards + 3 values |
| S6 | `forecastTempChart`, `forecastRiskChart` `D:821,827` | 5374 | Blank | 2 chart skeletons |
| S7 | `outbreakMap` `D:895`, map stats, `topRegionsList` `D:903` | 4302 | Zeros and a toast | Overlay on map, 4 values, 5 rows |
| S8 | `analyticsTotal`, `analyticsHealthRate`, 4 charts `D:923-977` | 4576 | Zeros and a toast | 2 values + 4 charts |
| S9 | `suggestionsBox` `D:992` | 2704 | Loader text | 3 to 4 rows |
| S10 | `result` `I:126` | 198 | Hidden until done | Result skeleton while analysing |
| S11 | `droneThumbnails`, `droneResultsTable` `D:726,757` | 4871 | Per-image status already works | Restyle only |

**No skeleton needed:** `historyList`, `prescriptionList`, `dashRecentDetections`, settings and notifications (all instant). Chat keeps its typing dots.

**Implementation rule.** Every region needs an end state for success, empty and error. S2 and S4 fall back to random numbers when the API fails, S7 and S8 add simulated points, and S5 falls back to a simulated forecast without drawing the S6 charts. The S6 skeletons must therefore also be cleared in the `catch` block (`D:5169`), or they will shimmer forever.

---

## 6. Expand-in-place: cards with more to show

| # | Card | Rendered at | Extra data already available |
|---|---|---|---|
| E1 | History rows `.history-item` | `D:3188` | `recommendation` (medicine, dosage, frequency, precaution, severity), `raw_class`, `response_time`, larger thumbnail |
| E2 | Recent detections | `D:3245` | Same as E1 |
| E3 | Prescription cards | `D:3212` | All fields already show; collapse to title, medicine and severity |
| E4 | Disease forecast days `.forecast-day-card` | `D:5248` | `tempMin`, `precipitation`. Shows a pointer cursor today but does nothing. |
| E5 | Heatmap cells `.heat-cell` | `D:5006` | Plant, disease, confidence. Hover tooltip only, with a pointer cursor. |
| E6 | Drone table rows | `D:5033` | Image and `recommendation`, when the API answered |
| E7 | Weather days `.forecast-day` | `D:2838` | `precipitation_sum`, description |
| E8 | Dashboard weather tile | `D:2578` | The 7-day data is already fetched |
| E9 | Finance recommendations | `D:3164` | All rows already show; collapse to title and first row |
| E10 | Top regions `.region-item` | `D:4559` | Diseases per city, from `allDetections` |
| E11 | Chart cards `.chart-card` | `D:818, 824, 953-971` | Larger chart |
| E12 | Total Detections card | `D:592` | Healthy and diseased split, from history |
| E13 | FAQ items | `P:280-300` | Already expands (`toggleFAQ`); restyle and animate |

**Do not make expandable:** Model Accuracy, Avg Response and Disease Classes (`D:598-615`) and their Analytics twins. They are fixed text with nothing behind them.

**Implementation rule.** E1 and E2 rows carry no identifier. Add a `data-` attribute holding the original index, remembering that the lists are drawn newest first. Lists are rebuilt with `innerHTML`, so use one click listener on the container. Expanding a chart needs the canvas parent to resize; Chart.js then follows.

---

## 7. Toggles, choices, modals and popups

### 7.1 Switches (`.switch > input + .slider`, CSS `D:411-416`)

| id | Line | Handler |
|---|---|---|
| `set2FA` | D:1278 | Disabled ("Coming Soon") |
| `notifMaster` | D:1400 | `toggleAllNotif(this.checked)` |
| `notifWeather`, `notifSoil`, `notifDisease`, `notifSpray`, `notifWeekly` | D:1410, 1420, 1430, 1440, 1450 | `saveSetting(...)`; class `notif-toggle` is queried by JS |
| `notifSound` | D:1460 | `saveSetting(...)` |
| `setAutoSave`, `setShowTech` | D:1585, 1609 | `saveSetting(...)`; used by Leaf Scan |
| `setCloudSync` | D:1619 | Disabled ("Premium") |
| `setShowCibil` | D:1654 | `saveSetting(...)` |
| `setBotSuggestions` | D:1722 | `saveSetting(...)` + `toggleSuggestionsVisibility(...)` |
| `setBotSound` | D:1732 | `saveSetting(...)` + `playBeep()` |
| `setBotAutoOpen` | D:1742 | `saveSetting(...)` |
| `setAnalytics` | D:1790 | `saveSetting(...)` |

Checkboxes: `rememberMe` (`L:213`), `agreeTerms` (`L:260`).

### 7.2 Other choice controls

Theme buttons `D:1334-1336`, accent dots `D:1348-1352`, crop chips in `#cropsChips` (saved only by the Save button), billing toggle `P:157-158`, payment methods `.payment-method[data-method]`, login tabs `L:171-172`, password eye buttons `L:206, 247, 327`, speaker and mic buttons `D:1952-1953`.

### 7.3 Native dialogs

`confirm`: D:2476, 3229, 4066, 4074, 4081, 4082. `prompt`: D:4083, L:843, L:853 (Apple demo). `alert`: D:4090, D:4117 (auto-logout).

### 7.4 Custom overlays

| Overlay | Where | Closes by |
|---|---|---|
| `forgotModal` | L:270 | Cancel, or the final step |
| `googleSignInDiv` (built in JS) | L:430 | ✕ button |
| `paymentModal` | P:309 | "Maybe Later" |
| `successModal` | P:369 | Going to the dashboard |
| `proUpgradeModal` (built in JS, inline styles) | D:2230 | Button or backdrop |
| `notifPanel` | D:571 | Click outside |
| `suggestionsBox` | D:992 | Click outside, Escape |
| `chatWindow` | D:1927 | ✕ or chat button |
| Leaflet popups | D:4478 | Leaflet |
| `toast` | D:1960, L:352, P:393 | Timer: 2.5 s, 3.5 s, 3 s |
| `.alert-toast` (built in JS) | D:5909 | Timer 5 s or × |

No modal has `role="dialog"`, a focus trap or Escape support. `showToast` differs by page: the dashboard takes `(msg, isError)`, the other two take `(msg, type)`. Do not merge them without an adapter.

---

## 8. Conflicts and risks

### 8.1 CSS

| # | Finding | Action |
|---|---|---|
| C1 | **Font rule on `*`** in every file (`D:11`, `I:8`, `L:15`, `P:8`). It beats any font set on `body`. | Change this rule itself. Include Noto Sans fonts for the Indian scripts, since most Latin fonts lack them. |
| C2 | Inline styles: 157 `style=""` in D, 13 each in L and P, 2 in I. JS also writes styles: 41 places in D, 11 in I, 8 in L, 1 in P. | Move static ones to classes. Keep every `display:none` that JS flips. |
| C3 | `!important` and CSS variables: none in any file. | Good starting point. Avoid adding `!important`, except where an inline style cannot be removed. |
| C4 | Inline hover handlers `D:2266`, `D:2404`. | Replace with CSS `:hover`. |
| C5 | **Missing animations.** `D` uses `spin`, `fadeIn` and `popIn` but never defines them, so dashboard spinners do not spin. | Define them in the shared CSS. |
| C6 | **Missing styles.** `alert-card`, `alert-icon`, `recommendation-card`, `recommendation-list`, `recommendation-item`, `rec-num` and `result-status-badge` have no CSS. | Style them; they are unstyled today. |
| C7 | `overflow-x:hidden` on `body` (L, P); `overflow:hidden` on `.login-wrapper`, `.map-container`, `.chat-window`, the hero cards and tables. | Will clip expanding cards and focus rings. |
| C8 | `body` is `display:flex` in D and I. | New elements added to `body` must be `position:fixed`. |
| C9 | Stacking: chat 999, notifications 1000, toast 9999, Pro modal 10000. Leaflet controls use up to 1000, so they can cover the chat window. | Define a z-index scale and put `isolation:isolate` on `.map-container`. |
| C10 | Dark theme overrides only some classes (`D:481-519`). Inline whites and greys ignore it. Modals, map, drone and forecast are not covered. | Build the tokens with a dark set from the start. `body.dark-theme` must stay. |
| C11 | Class names shared by different designs across pages: `.brand-logo`, `.toast`, `.error-msg`, `.features-list`, `.modal-overlay`, `.spinner`. | Migrate one page at a time if moving to a shared stylesheet. |
| C12 | `dashWeatherContent` keeps its `loader` class after data arrives (`D:627`). | Remove the class when handing off from the skeleton. |
| C13 | Old breakpoints at 1100, 900 and 700 px (`D:290, 471, 477, 478`, `I:77`, `L:133`, `P:129`). | Harmless at 1280 and above. Add none. |

### 8.2 JavaScript

| # | Finding | Why it matters |
|---|---|---|
| R1 | `saveProfile` sets `textContent` on `#userName` (`D:3930`), which deletes `#proBadge` until reload. | Put the name in its own element, or accept it. |
| R2 | Clicking a notification closes the whole panel: the list is redrawn, so the click looks like it came from outside (`D:5998`). | Will cut off any animation on that item. |
| R3 | No `invalidateSize()`. The map starts 100 ms after its section opens. | Any size or scale animation on the map will leave grey tiles. Fade only, or call it afterwards. |
| R4 | Charts are created in visible containers. | Cover the canvas with a skeleton. Do not hide it with `display:none`. |
| R5 | `toggleAllNotif` writes inline `opacity:1` on checkboxes that CSS keeps at 0 (`D:4024`). | A restyled switch may show the native checkbox. |
| R6 | `showToast` never clears the previous timer, and the map and analytics fire toasts back to back. | The second toast disappears early. |
| R7 | `soilChart` draws once per page load (`window.soilFullLoaded`). | After a city change, the Soil page shows the old city. |
| R8 | **Existing bug:** after a payment, `P:511` reads `#payAmount`, which the spinner has already replaced. It throws, the button stays on "Processing...", and the payment modal cannot open again until reload. | Fix it as part of B7. |
| R9 | A demo notification appears 5 s after every dashboard load (`D:6022`). | Will land on top of entrance animations. |
| R10 | If `/predict` fails during a drone scan, **random made-up results are shown as real** (`D:4919-4940`). | A polished design makes this more convincing. Recommend a "demo data" label there, and on the map and soil fallbacks. |

### 8.3 Existing functional problems, outside a visual revamp

Reported so they are not mistaken for revamp regressions:

1. **Online login erases local history and settings.** `L:674` replaces the stored user with the server record, which has no history or settings. Nothing ever reads `/api/predictions/history`.
2. **Password changes never reach the server** (`D:3961`, `L:1044`). With the server running, the old password still works and the new one does not.
3. **Delete account is local only** (H5).
4. **The login reply includes the stored password** (`api/main.py:309`), which is then cached in browser storage.
5. Local history uses `healthStatus`, but the map reads `health_status` (`D:4250`), so the user's healthy scans show as diseased.
6. Wording disagrees: the drone limit is 50 in the app and 100 in the Pro modal and pricing. The chatbot is "GPT-4" in `D:2227` and on the sign-up banner (`L:226`), "GPT-powered" on pricing (`P:217`), and Gemini in the chat header.

---

## 9. Rules for every later phase

1. Keep every id, queried class, `onclick` string, `data-*` attribute, storage key and endpoint. Appendix A lists the ids.
2. Do not edit chat logic: `D:3268-3567` (canned replies), `D:3594-3788` (Gemini and sending). Restyle through `.chat-*`, `.msg`, `.suggestion-btn`, `#chatBody` and `#typingIndicator`.
3. Do not edit auth logic in `L:462-557`, `L:632-889` or `L:916-1058`, beyond button states.
4. Use plain `<script src>` files, not ES modules. Modules do not load when a page is opened directly from disk.
5. Respect `prefers-reduced-motion` in every animation.
6. Migrate and check one page at a time.

---

## 10. Migration checklist

The brief does not define Phases 3 and 4. **Assumed split:** Phase 3 covers the shared shell, Login, Dashboard home, Leaf Scan, History and chat, matching the Figma screens. Phase 4 covers the sections with no Figma screen, plus Pricing. Move rows if your phases differ.

### Before Phase 3

- [ ] Token spec received, light and dark
- [ ] Decisions in 0.4 answered
- [ ] Frontend committed to `ui-revamp`, so git can restore it
- [ ] "Before" screenshots of each page at 1280, 1440 and 1920 px
- [ ] Test account with history (healthy and diseased) and an active Pro trial

### Phase 3

**Login**
- [ ] C1 font rule, tokens, two-column layout
- [ ] B3, B4, B5, B6 button states, including every error path
- [ ] `forgotModal`: all 4 steps, OTP typing, paste and backspace
- [ ] Google popup fallback `googleSignInDiv` restyled in place
- [ ] Check: email login online and offline, sign-up, wrong password, Enter key, Google, Apple demo

**Shell (sidebar, top bar, toasts) on Dashboard and Leaf Scan**
- [ ] Icons beside, not inside, `data-i18n` elements
- [ ] Pro lock icons, Pro badge and the three `proStatusSection` states
- [ ] H1 logout hold
- [ ] Notification panel and `proUpgradeModal`
- [ ] Check: every menu item, all 8 languages, dark theme, deep link from Leaf Scan

**Dashboard home**
- [ ] S1, S2, C12; E2, E8, E12
- [ ] Check: no internet, empty history, "View All"

**Leaf Scan**
- [ ] Drop zone, preview, B1, S10, result card
- [ ] Check: healthy, diseased, low confidence, server off, auto-save off, technical details off

**History**
- [ ] E1, H2
- [ ] Check: 0, 1 and 50 rows, rows without an image, short click does not clear

**AI Assistant (appearance only)**
- [ ] Header, bubbles, chips, input, mic and speaker states
- [ ] Check: Pro reply, free-user reply, server off, voice, suggestions hidden by setting

### Phase 4

- [ ] **Drone:** B2 with real progress, B12, H6, E5, E6, C6 badge style, R10 label. Check 1, 5 and 50 images, and server off.
- [ ] **Forecast:** S5, S6 including the `catch` path, E4, C6 alert and recommendation styles
- [ ] **Outbreak map:** S7, E10, B13, C9, R3. Check filters, popups, and leaving and returning.
- [ ] **Analytics:** S8, E11, B14, chart colours from tokens
- [ ] **Weather:** S3, S9, E7. Check keyboard use of suggestions and an unknown city.
- [ ] **Soil:** S4
- [ ] **Finance:** E9. Keep the DEMO tag. Check valid and invalid PAN.
- [ ] **Prescription:** E3, including high-severity style
- [ ] **Settings, 10 panels:** all switches, R5, B8 to B11, H3, H4, H5. Check each value survives a reload.
- [ ] **Pricing:** billing toggle, plan cards, E13, `paymentModal`, `successModal`, B7, R8

### After each page

- [ ] No console errors that were not there before
- [ ] Every Appendix A id for that page still exists once
- [ ] Light and dark, English and one Indian language, at 1280 and 1920 px
- [ ] Keyboard only, and with reduced motion on

---

## Before pushing or deploying

- [ ] **EmailJS:** in the EmailJS dashboard, restrict allowed origins/domains to the real site and set a rate limit if the plan allows. Rotate the public key if the repo ever becomes public. The key, service ID and template ID are hardcoded at `login.html` lines 366-368.
- [ ] **Google OAuth:** in Google Cloud Console, confirm the authorised JavaScript origins list only the real site and localhost. The client ID is at `login.html` line 363.

---

## Appendix A. Ids that JavaScript depends on

Generated by script from the backed-up files. Format: `id` (markup line; JS lines that look it up). Ids built at run time: `thumb-<n>` (`D:4854`), `panel-<name>` (`D:3814`), `forgotStep<n>` (`L:909`).

### `dashboard.html`

**Looked up by id (126):**

- `userAvatar` (547; 2181, 3932)
- `userName` (548; 2174, 3930)
- `proBadge` (548; 2313)
- `userEmail` (549; 2178)
- `proStatusSection` (552; 2314)
- `pageTitle` (564; 2157, 2447, 2449)
- `notifBell` (567; 5895, 5897, 6000)
- `notifBadge` (569; 5967)
- `notifPanel` (571; 5977, 5999)
- `notifList` (576; 5930)
- `greetName` (583; 2179, 3931)
- `totalDetections` (595; 3180)
- `weatherLocation` (624; 2575)
- `dashWeatherContent` (627; 2574)
- `dashSoilChart` (641; 2598)
- `dashRecentDetections` (652; 3238)
- `droneUploadArea` (672; 4796)
- `droneFileInput` (676; 672, 5138)
- `droneAnalysisArea` (680; 4836, 5131)
- `droneTotalCount` (685; 4837)
- `droneProcessingCount` (689; 4895, 4950)
- `droneHealthyCount` (693; 4948)
- `droneDiseasedCount` (697; 4949)
- `droneProgressCount` (706; 4838, 4952)
- `droneProgressBar` (709; 4953)
- `droneActivePods` (712; 4894, 4951)
- `processBtn` (718; 4877, 5135, 5136, 5137)
- `downloadReportBtn` (719; 4972, 5134)
- `droneThumbnails` (726; 4847)
- `droneHeatmapWrap` (730; 4979, 5132)
- `droneHeatmap` (733; 4987)
- `droneResultsCard` (743; 4980, 5133)
- `droneResultsTable` (757; 5029)
- `currentRisk` (778; 5269, 5270)
- `currentRiskLocation` (780; 5151)
- `peakRiskDay` (784; 5274)
- `peakRiskValue` (786; 5275)
- `safeDays` (790; 5278)
- `forecastDays` (799; 5236)
- `forecastAlerts` (808; 5282)
- `forecastRecommendations` (811; 5371)
- `recommendationList` (813; 5359)
- `forecastTempChart` (821; 5385)
- `forecastRiskChart` (827; 5417)
- `mapTotalDiseased` (840; 4540)
- `mapTotalHealthy` (845; 4541)
- `mapHotspots` (850; 4542)
- `mapTotalLocations` (855; 4543)
- `mapDiseaseFilter` (863; 4495)
- `mapPlantFilter` (868; 4496)
- `mapDateFilter` (876; 4497)
- `topRegionsList` (903; 4570)
- `analyticsTotal` (927; 4641)
- `analyticsTodayCount` (929; 4642)
- `analyticsHealthRate` (945; 4643)
- `diseaseChart` (956; 4673)
- `plantChart` (962; 4703)
- `trendChart` (968; 4739)
- `healthChart` (974; 4773)
- `locationInput` (990; 2680, 2685, 2705, 2757)
- `suggestionsBox` (992; 2687, 2706, 2758, 2771, 2808)
- `weatherContent` (994; 2688, 2690, 2814)
- `soilLocationLabel` (1006; 2865)
- `soilNow` (1012; 2878)
- `soilAvg` (1017; 2879)
- `soilMax` (1022; 2880)
- `soilMin` (1027; 2881)
- `soilChart` (1032; 2892)
- `soilAdvice` (1034; 2890)
- `panInput` (1048; 2898)
- `cibilResult` (1051; 2899)
- `financeIntroCard` (1055; 2959)
- `financeRecommendationsCard` (1082; 2960)
- `recommendationsSubtitle` (1086; 2963)
- `financeAdvice` (1089; 2962)
- `prescriptionList` (1102; 3204)
- `historyList` (1121; 3177)
- `settingsAvatar` (1160; 3849, 3933)
- `setName` (1170; 3843, 3916)
- `setEmail` (1180; 3844)
- `setPhone` (1190; 3845, 3921)
- `setFarmerId` (1200; 3846, 3922)
- `setFarmName` (1210; 3847, 3923)
- `setFarmAddress` (1220; 3848, 3924)
- `oldPwd` (1245; 3962, 3976)
- `newPwd` (1255; 3939, 3963, 3977)
- `newPwdStrength` (1256; 3940, 3979)
- `confirmPwd` (1266; 3964, 3978)
- `setAutoLogout` (1288; 3852)
- `setLanguage` (1314; 3911)
- `setFontSize` (1363; 3862)
- `setDensity` (1377; 3863)
- `notifMaster` (1400; 3867)
- `notifWeather` (1410; 3868)
- `notifSoil` (1420; 3869)
- `notifDisease` (1430; 3870)
- `notifSpray` (1440; 3871)
- `notifWeekly` (1450; 3872)
- `notifSound` (1460; 3873)
- `setFarmSize` (1499; 3881, 4034)
- `setFarmUnit` (1500; 3882, 4035)
- `setFarmingType` (1513; 3883, 4036)
- `setIrrigation` (1528; 3884, 4037)
- `setSeason` (1544; 3885, 4038)
- `setConfThreshold` (1571; 3888)
- `setAutoSave` (1585; 3889)
- `setImgQuality` (1595; 3890)
- `setShowTech` (1609; 3891)
- `setCurrency` (1639; 3894)
- `setShowCibil` (1654; 3895)
- `setBank` (1664; 3896)
- `setTenure` (1683; 3897)
- `setBotPersonality` (1708; 3900)
- `setBotSuggestions` (1722; 3901)
- `setBotSound` (1732; 3902)
- `setBotAutoOpen` (1742; 3903)
- `setBotAvatar` (1752; 3904)
- `setProfilePublic` (1777; 3907)
- `setAnalytics` (1790; 3908)
- `chatWindow` (1927; 3261, 5737)
- `chatBody` (1936; 3570, 3579)
- `chatSuggestions` (1945; 4095)
- `voiceMicBtn` (1952; 5518, 5591)
- `speakerBtn` (1953; 5675)
- `chatInput` (1954; 3264, 3729, 3805, 5539, 5602, 5606)
- `toast` (1960; 3819)

**Created by script or absent from markup:** `proUpgradeModal` (2234, 2289), `typingIndicator` (3589), `mongoBadge` (4619), `totalUsers` (4647)

**Present but not looked up by literal id (section targets, CSS or run-time names):** `dashboard`, `drone`, `droneProgress`, `forecast`, `outbreakmap`, `outbreakMap`, `analytics`, `analyticsHealthSub`, `weather`, `soil`, `soilStats`, `finance`, `prescription`, `history`, `settings`, `panel-profile`, `panel-security`, `set2FA`, `panel-appearance`, `panel-notifications`, `panel-farming`, `cropsChips`, `panel-detection`, `setCloudSync`, `panel-finance`, `panel-chatbot`, `panel-privacy`, `panel-about`, `chatBtn`

**Other selectors used by script:** `[onclick*=history]` (650), `[data-i18n]` (2147), `.section.active` (2153), `.greeting` (2162), `.menu-item.pro-feature` (2296), `.section` (2438), `.menu-item` (2439, 4187), `.suggestion-item` (2772), `.location-search` (2807), `.settings-panel` (3812), `.settings-nav-item` (3813), `.theme-option` (3856, 3985), `.color-option` (3860, 4005), `#cropsChips .chip` (3877), `.notif-toggle` (4024), `#cropsChips .chip.active` (4033), `#analytics h2, #analytics h1` (4618), `.thumb-status` (4900, 4957)

### `index.html`

**Looked up by id (23):**

- `userAvatar` (97; 164)
- `userName` (98; 161)
- `userEmail` (99; 162)
- `greetName` (106; 163)
- `uploadArea` (113; 186)
- `fileInput` (118; 113, 193)
- `preview` (120; 175)
- `detectBtn` (122; 178, 201)
- `errorMsg` (124; 180, 202)
- `result` (126; 179, 286)
- `resultTitle` (127; 292)
- `rPlant` (128; 293)
- `rDisease` (129; 294)
- `rStatus` (130; 295)
- `rConfidence` (131; 296)
- `rConfidenceFill` (132; 308)
- `rTime` (133; 299, 302)
- `recommendation` (135; 311)
- `rMedicine` (137; 314)
- `rDosage` (138; 315)
- `rFrequency` (139; 316)
- `rPrecaution` (140; 317)
- `rSeverity` (141; 318)

**Other selectors used by script:** `.result-row` (299)

### `login.html`

**Looked up by id (36):**

- `formTitle` (166; 573, 576)
- `formSubtitle` (167; 574, 577)
- `tabLogin` (171; 568)
- `tabSignup` (172; 569)
- `loginSection` (196; 570)
- `loginEmail` (199; 372, 633, 894)
- `loginEmailErr` (200; 636, 638, 639, 702, 703)
- `loginPassword` (205; 634, 1060)
- `loginPassErr` (208; 637, 640, 684, 685, 711, 712)
- `rememberMe` (213; 635)
- `loginBtn` (217; 642)
- `signupSection` (221; 571)
- `signupName` (231; 740)
- `signupNameErr` (232; 746)
- `signupEmail` (236; 610, 741)
- `signupEmailErr` (237; 611, 747, 798, 799, 817, 818)
- `signupPhone` (241; 742)
- `signupPassword` (246; 588, 743, 1061)
- `bar1` (250; 589)
- `bar2` (251; 589)
- `bar3` (252; 589)
- `bar4` (253; 589)
- `strengthText` (255; 590)
- `signupPassErr` (256; 748)
- `agreeTerms` (260; 744)
- `signupBtn` (264; 751)
- `forgotModal` (270; 892, 898)
- `forgotEmail` (280; 894, 900, 917, 1062)
- `forgotEmailErr` (281; 918)
- `otpEmailDisplay` (294; 927)
- `demoOtpDisplay` (304; 953, 954, 961, 962, 969, 970, 1029, 1033, 1037)
- `otpErr` (307; 1002)
- `newPassword` (326; 901, 1045)
- `confirmPassword` (332; 902, 1046)
- `confirmPassErr` (333; 1047)
- `toast` (352; 560)

**Created by script or absent from markup:** `googleSignInDiv` (432, 466), `gsi-button-render` (456)

**Present but not looked up by literal id (section targets, CSS or run-time names):** `forgotStep1`, `forgotStep2`, `otpInputs`, `forgotStep3`, `forgotStep4`

**Other selectors used by script:** `.error-msg` (745, 904), `.otp-input` (903, 979, 1000, 1012), `.otp-input[data-index="0"]` (957, 965, 974, 1041)

### `pricing.html`

**Looked up by id (14):**

- `monthlyBtn` (157; 408)
- `yearlyBtn` (158; 409)
- `proPriceAmount` (203; 411)
- `proPricePeriod` (204; 412)
- `proYearlyInfo` (206; 413)
- `paymentModal` (309; 458, 462, 507)
- `summaryPlan` (320; 452)
- `summaryPrice` (324; 453)
- `summaryGST` (328; 454)
- `summaryTotal` (332; 455)
- `payBtn` (356; 472)
- `payAmount` (357; 456, 511)
- `successModal` (369; 508)
- `toast` (393; 400)

**Present but not looked up by literal id (section targets, CSS or run-time names):** `paymentBox`

**Other selectors used by script:** `.plan-card.popular` (414), `.payment-method` (466), `.plan-card` (541), `.cta-btn` (542, 543, 544)

---

## Summary

- **Safe to start:** the four pages are backed up and checked, and work is on the `ui-revamp` branch. Commit the frontend before Phase 3, because git does not track it yet.
- **Dashboard is most of the work:** it holds 11 sections, 10 settings panels and nearly all of the interactions. The other three pages are small.
- **The interactions fit the code:** 5 actions need Hold to Confirm (a sixth is optional), 12 buttons need progress states (2 more are optional), 10 regions need skeletons, and 12 kinds of card have more to show.
- **Main technical trap:** scripts rewrite the contents of buttons, translated text and lists, so decoration placed inside them disappears.
- **Two things asked for do not exist:** deleting a single history item, and clearing the chat.
- **Needs attention outside the revamp:** passwords are not hashed, and logging in online erases local scan history.

---

## Phase 1 done

The design system exists. No page has been restyled and no page markup, id, handler or API call changed. Not committed.

**Figma was not used** (not connected this session). Tokens follow the Phase 1 brief, checked by eye against the five desktop screens shared in chat.

### Files

| File | Contents |
|---|---|
| `css/tokens.css` | Colour, type, radius, spacing, layout and motion tokens, and the Google Fonts import (with Noto Sans for the Indian scripts, C1). Durations drop to near zero under `prefers-reduced-motion`. |
| `css/components.css` | App shell, sidebar, button, badge, card, stat, input, table list, confidence mini-bar, leaf thumbnail, chip, type utilities, focus ring. Class list at the top of the file. |
| `js/icons.js` | `window.CropIcons` with `svg(name, opts)` and `render(root)`. Plain script, not a module (rule 4). |
| `styleguide.html` | Every token and component. Development page only. |

Each of the four pages now has two `<link>` lines just before `</head>`. They do not load `icons.js` yet.

### Scoping under `.ui-v2`

The old CSS already uses `.sidebar`, `.btn`, `.card`, `.chip`, `.stat` and `.confidence`, so **every component rule is scoped under `.ui-v2`**, which no page uses yet. Only `:root` variables are global. The mini-bar is `.meter`, to stay clear of `.confidence`.

To migrate a page:

1. Add `class="ui-v2"` to `<body>`.
2. Delete that page's old rules for each class as you move it. Old properties the new rules do not set still apply, and `body.dark-theme .card` style rules outrank the new ones.
3. Keep the JS-queried class beside the new one, for example `class="menu-item sidebar__item"`. The sidebar accepts both `.active` and `.is-active`.
4. Call `CropIcons.render()` after adding `data-icon` elements, and keep them beside `data-i18n` elements, not inside.

### Line numbers

The live pages are 2 lines longer than the backups this plan cites. Add 2 to any line at or after `</head>`: `dashboard.html` from 521, `index.html` from 79, `login.html` from 141, `pricing.html` from 135. CSS line numbers are unchanged. The "Before pushing" section is already updated.

### Checked

Headless Chrome at 1440x900, each backup against its live page, with the API and weather calls blocked:

- Screenshots identical on all four pages with animations frozen.
- Computed styles identical, apart from the position of the floating chat button, which was mid-animation.
- No console errors before or after.
- Styleguide at 1280 and 1920: fonts load, no errors, no horizontal overflow, focus ring visible on Tab.

Not covered: dark theme, other browsers, a running API.

### Open for Phase 2 and 3

- **Dark theme:** the brief gave no dark tokens, so there are none. `body.dark-theme` still works on the old styles. Dark values are needed before a migrated page can support it.
- **1280px:** `.app-shell` has `min-width:1280px` as specified. Headless Chrome draws no scrollbar, so a 1280px window with a classic Windows scrollbar was not tested and will probably scroll sideways by about 15px.
- **Offline:** without the network, fonts fall back to the system font.
- **Not built yet:** Hold to Confirm, Button-to-Progress, Skeleton Handoff, Expand-in-place, modals, toasts, switches, the z-index scale (C9) and the missing keyframes (C5).
- The decisions in 0.4 are still open.

---

## Phase 2 done

The motion library exists and can be tried in `motion-lab.html`. **No page loads it yet**, and no page was restyled or edited in this phase. Not committed.

### Files

| File | Contents |
|---|---|
| `js/motion.js` | `window.Motion`. A plain script (IIFE), because the pages do not use modules. The rules are at the top of the file. |
| `css/motion.css` | Styles for every pattern, plus the z-index scale (C9) and `--toast-bottom` / `--toast-right`. |
| `motion-lab.html` | Every pattern in isolation, a reduced-motion toggle and an FPS readout. Development page only. |

`css/components.css` gained one documentation note, about `.btn__label`.

### Loading it in a page (Phase 3)

After `components.css`: `<link rel="stylesheet" href="css/motion.css">`. Before the page's own script: `<script src="js/motion.js"></script>`. Order matters: `motion.css` must come after `components.css`.

### Rules that come from the Phase 0 audit

1. Effects are drawn with `::before`/`::after` and custom properties on the element, never with injected children.
2. Buttons are `<button class="btn"><span class="btn__label" data-i18n="key">Label</span></button>`. Scripts and i18n may rewrite only the label. Progress still works if a handler replaces everything.
3. The backdrop, toasts, hint and expanded panel are created once, in `<body>`.
4. Listeners are delegated, and an expanded card is found again by `data-expand-key`, so lists can re-render at any time.
5. Skeletons are drawn in a sibling overlay. A region's contents and loading code are not touched.
6. An element can use one `::before` effect at a time: do not put Hold to Confirm and a custom `::before` on the same button.

### Reference

| Pattern | Attributes | API and events |
|---|---|---|
| Toggle squash | `data-toggle` on the label, with the input followed by one element. Works on the old `.switch` markup. | None needed |
| Hold to confirm | `data-hold-confirm="1200"` (ms), `data-hold-hint="text"`, `data-hold-stage` | `confirmed` event, then the button's own `onclick` runs. `preventDefault()` on the event skips the `onclick`. `Motion.hold.isConfirmed()` |
| Magnetic button | `data-magnetic` or `data-magnetic="0.35"` | None needed. Movement is capped at 18px. |
| Skeleton handoff | `data-skeleton` (shape from current contents) or `data-skeleton="#template"`, `data-skeleton-count="7"`. `aria-busy="true"` / `"false"` drives it without code. | `Motion.skeleton.start(el)`, `.handoff(el)`, `.watch(el, promiseOrFunction)` |
| Button to progress | `data-progress-button` | `Motion.progressButton(btn, promiseOrXhr)`, `Motion.progress(btn, 0..1)` or `null` for indeterminate. `progressstart` event with `detail.waitUntil(promise)` |
| Velocity tilt | `data-velocity-tilt` on a wrapper | `Motion.velocityTilt(wrapper, map)` returns `{ destroy }` |
| Pulse to confirm | None | `Motion.pulse(el, 'lime' \| 'green' \| 'coral')`, `Motion.shake(el)` |
| Expand in place | `data-expand` or `data-expand="#template"`, `data-expand-key`, `data-expand-width`, `data-expand-label`, `data-no-expand` on a child | `Motion.expand.open(card)`, `.close()`. Events `expand:open` (`detail.key`, `.card`, `.detail` to fill) and `expand:close` |
| Rubber band | `data-rubber-band` on the content (`<main>`) or on an inner scroller, `data-no-rubber` to opt out | None needed |
| Stage the focus | None | `Motion.stage(el, { dismiss, trap, lift, onClose })` returns `{ close }` |
| Toast, feedback | None | `Motion.toast(text, { type: 'success' \| 'error' \| 'info', duration })`, `Motion.feedback(el, text, type)` |
| Reduced motion | `html[data-motion]`, set by the library | `Motion.reduced()`, `Motion.setReducedMotion(true \| false \| null)` |

### How it maps to the audit

- **H1 to H5:** keep each `confirm()` and change its guard to `if(!(window.Motion && Motion.hold.isConfirmed()) && !confirm('…')) return;`. A completed hold skips the dialog. Without that edit, or if the library fails to load, the old dialog still appears.
- **B1 to B14:** call `Motion.progressButton` from the handler, so that success and failure come from the real branch. `data-progress-button` alone follows the handler's `disabled` flag. It cannot tell success from failure, so it never shows a check mark.
- **B2 (drone):** use `Motion.progress(btn, done / total)`.
- **R3 (map):** the tilt goes on a wrapper around `.map-container` and is removed completely at rest.
- **R5:** solved. The native checkbox stays invisible even when a script sets `opacity:1`.
- **R6:** `Motion.toast` gives each message its own timer. The pages' `showToast` functions are unchanged.

### Behaviour worth knowing

- **Expand uses a twin.** A body-level panel morphs out of the card's exact position while the real card is hidden, instead of moving the card itself. Moving it would break lists that re-render. Ids are stripped from the copy, but classes are not, so avoid page-wide `querySelectorAll` on card classes while a panel is open. Not for `<tr>` elements.
- **Expand uses FLIP only.** The View Transitions API was not needed.
- **Screen readers** cannot hold a button, so they get a second step: "Activate again to confirm".
- **Pulse rings are clipped** on elements with `overflow:hidden`.
- **The dashboard's chat button** sits bottom-right, where toasts appear. Set `--toast-bottom` there.
- **English text** in the library: "Hold to confirm" (override with `data-hold-hint`), "Activate again to confirm", "Done", "Failed", "Close", "Dismiss". See decision 5 in 0.4.

### Checked

Headless Chrome, with real mouse, wheel and keyboard input:

- Every pattern in the lab passes, including keyboard use, reduced motion, hostile button rewrites, re-rendering a list while a row is open, and Esc halfway through an animation.
- Injected into each of the four pages, the library changes no computed style and no pixel, and adds no console errors.
- On the dashboard, the old `.switch` works as `data-toggle`, and a held Log out reaches the existing dialog.
- A real upload to a local test server shows real progress, then a check mark on 200 and the error state on 500.
- Frame times, at normal speed and with the CPU slowed 4x: 95% of frames under 9 ms for every pattern. Single slow frames were seen on the first stage (67 ms) and during one skeleton handoff (33 ms).

Not checked: Firefox, Safari, a physical trackpad, a screen reader, a real mid-range laptop.

## Phase 3 done: Login, Leaf Scan, Pricing

Restyled `login.html`, `index.html` and `pricing.html` with `tokens.css`, `components.css` and `motion.js`.
New file: `js/i18n.js` (translations for these pages; it stores the language where the dashboard reads it).
`dashboard.html` was not changed in this phase. Backups in `_backup_pre_revamp/` were already there and were not touched.

### Login data-loss bug
- **Cause:** after a server login, `doLogin()` did `users[email] = data.user`. The server record has no `history` or `settings` (they exist only in the browser), so both were wiped.
- **Fix:** `cacheUser()` lays the server fields over the local record and keeps local history, settings and a paid Pro plan. Signup uses it too.

### Also fixed
- Pricing: "Pay Securely" threw a `TypeError` because it destroyed `#payAmount` and then read it.

### Differences from the design
- No phone-OTP button (no such login exists); Google and Apple are the outline buttons.
- No "Download prescription", "Save to history" or "Take photo". Scans still auto-save.
- No AI Assistant sidebar link or badge: the dashboard chat has no section to link to.
- The API returns no bounding box, description, precaution or severity, so those stay hidden until it does.
- The sidebar also lists Disease Forecast, Analytics and Settings. Phase 4 should match.

### Translation
- Login and Leaf Scan labels: all 8 languages. Toasts, the scan error/warning text and server data (disease, medicine) stay English.
- Pricing: headings and buttons only. Feature lists, FAQ, payment and success windows stay English.
- The translations are machine-written. A native speaker should check them.

### Checked (headless Chrome, live API)
- No script errors. The only console errors seen were Google's sign-in status check being refused for `file://` pages, and failed downloads while the PC was out of memory.
- Signup, duplicate signup, wrong password, login, and history/settings surviving login.
- Password reset in demo-OTP mode, scan with auto-save, API-down message, billing toggle, payment simulation, plan and FAQ expand.
- Languages, 1280 and 1920 layout checks, reduced motion.

### Not checked
- Completing a real Google sign-in, sending a real OTP email, the Apple prompt flow, offline (server down) login.
- The detection box with real API data.
- Every sidebar link: Weather, History and Settings were clicked through; the others use the same mechanism.

### Please test by hand
1. Serve the site the way you normally do and sign in with Google.
2. "Forgot?" with a real inbox: check the OTP email arrives.
3. Log in with an account that has history; confirm it is still there.
4. Upload by drag and drop, both onto the large panel and onto the bar below it.
5. Click Drone Scan, Disease Forecast and Analytics from Leaf Scan with a free and a Pro account.
6. Switch to Kannada, Tamil and Hindi and read the wording.

Known and not changed: "Reset password" updates only this browser's copy, not the server, so server login still expects the old password.

## Phase 4 done: Dashboard and all its sections

Restyled `dashboard.html`: shell, Home, Drone Scan, Disease Forecast, Outbreak Map, Analytics, Weather, Soil, Finance, Prescription, History, AI Assistant, and Settings (10 panels).
New files: `css/dashboard.css` (layout of the sections, dark theme last) and `js/dashboard-ui.js` (display helpers, no API calls).
Also changed: `js/i18n.js` (new texts), `js/icons.js` (14 icons), and one line in `index.html` (the AI Assistant sidebar link). `login.html`, `pricing.html` and the backup were not touched.

Every original id, function and translation key is still there, and every original API call is unchanged. One call was added: Home loads `GET /api/predictions/outbreak?limit=200` once, for the "Outbreaks within 25 km" card.

### Counts against this plan
| Pattern | Plan | Built |
|---|---|---|
| Hold to Confirm | 5 + 1 optional | All 6. Clear drone scan needs a hold only once there are results. |
| Button to Progress | 12 in the whole app | B2 and B8 to B12 are on the dashboard. The optional B13 and B14 are done too, and History has its own Export button. |
| Skeleton Handoff | 10 regions | S1 to S9 are on the dashboard. Extra: drone tiles and the Home outbreak card. |
| Expand in place | 12 card kinds | E1 to E12. Extra: the 3 fixed stat cards (asked for in Phase 4, although section 6 advised against it), Home soil and drone, the Soil chart, drone tiles. |

### To fix properly later
1. **Drone Scan invents results when a scan fails.** They are kept, but now carry an amber "Demo data — scan failed" badge on tiles, rows and details, plus a note in the report. They still count in the healthy/diseased totals.
2. **`/predict` answers HTTP 200 with `status:"error"` when it fails.** The old drone code showed that as "diseased". The page now treats it as a failed scan; the API should send an error code.
3. **Soil moisture is always simulated.** Open-Meteo returned only empty values when checked. Now badged "Demo data".
4. **The outbreak map is mostly simulated.** Reports without GPS are placed near a random city. The page and popups now say so. Analytics mixes in the same points when there are few real reports.
5. The user's own detections always appear on the map as diseased: the code reads `health_status`, but history saves `healthStatus`.
6. Delete account removes only this browser's copy. There is no delete call to the server, and there was none before.
7. Built-in notifications state things that did not happen, for example a PM Kisan payment.
8. The drone limit is 50 images, but the Pro window promises 100. The "Kubernetes pods" counter is only for show.

### Translation
- The new texts are machine-written in all 8 languages. A native speaker should check, first: the hold hints (`d_hold_*`), the delete dialog (`d_del_*`), the soil advice (`d_soil_*`) and the severity words (`d_critical`, `d_high`, `d_moderate`, `d_low`).
- Still English: settings rows, finance text, weather and disease names, farming advice, notifications, toasts, and most labels in Forecast, Map and Analytics.

### Checked
Headless Chrome with real mouse and keyboard input, against a **simulated** API. The live API was not used, because every `/predict` call saves a record to MongoDB.

- Every section in all 8 languages at 1280px, and in English at 1920px, in dark theme and with reduced motion: no overflow, no console errors.
- With the API and weather service down, with no history, and with a free account.
- Map pins line up and open the right popup after dragging, tilting and resizing.
- Every switch, select and save in Settings, wrong passwords, and all holds: a tap does nothing, a hold works, and no browser pop-up appears.
- Sidebar links both ways between Leaf Scan and the dashboard.

### Not checked
The live API and real map tiles, a real Gemini answer, voice input, real field photos, Firefox, Safari, a screen reader.

### Please test by hand
1. [ ] Start the API, log in, and check your name, scan count and weather on Home.
2. [ ] Click every sidebar item, from the dashboard and from Leaf Scan.
3. [ ] Scan a leaf, return to Home, and open it under Recent detections.
4. [ ] Drone Scan: upload 5 to 10 real photos, start, then download the report. Stop the API and repeat; every result must say "Demo data — scan failed".
5. [ ] Outbreak Map: drag quickly, zoom, click pins, use the filters, leave the page and come back.
6. [ ] Weather: search for a city, then check that Soil and Forecast use it.
7. [ ] Ask the AI Assistant a question in English and one in Kannada. Try the mic and the speaker.
8. [ ] History: search, filter, open a row, export. Export before you test Clear all.
9. [ ] Settings: change something in each panel and reload the page.
10. [ ] With a spare account: hold Reset, then Delete account.
11. [ ] Open Drone Scan, Forecast and Analytics with a free account.
12. [ ] Try dark theme, then Tamil and Hindi, on your own screen.

## Phase 5 QA report (19 December 2026)

Checked in headless Chrome. The end-to-end run used the real API and the real database. Motion, language and demo-label checks used a fake backend, so they wrote nothing.

### Fixed

- **Delete account** now says what it does: it removes the data in this browser only, not the server account. Type-DELETE and hold-to-confirm are unchanged. New strings are in all 8 languages. **A real delete endpoint is still needed.**
- **Unlabelled made-up data** now carries a "Demo data" label: outbreak map tiles and regions, analytics charts, forecast fallback, soil cards and their expanded view, finance recommendations, built-in notifications, the Kubernetes pod count, the farmer count and the demo payment. The drone totals, heatmap and downloaded report say how many results are demo ones.
- **Motion:** nothing now runs longer than 320ms (except hold-to-confirm and the loading loops below), and only transform, opacity and filter are animated. Width and colour transitions were removed or converted.
- **Layout:** long demo badges wrap instead of being cut off (seen in Tamil and Kannada).
- **Accessibility:** toasts and scan results are announced to screen readers, login and pricing have a main landmark, and the dark theme's delete button now has readable text (was 2.0:1).
- **Cleanup:** 36 `console.log` lines removed, including ones that printed one-time codes and sign-in data.

### Checked

- **Regression against `_backup_pre_revamp/`:** no id, `data-i18n` key, function, storage key or fetch call is missing. `/predict` on Leaf Scan is now sent with XHR (for upload progress). Some duplicate handlers were merged into one, hover handlers became CSS, and the Pro pop-up's outside-click close is now done by the shared dialog.
- **Real API:** signup, login, one leaf scan (Tomato early blight, 99.22%), history, a chatbot question, the outbreak map and settings save all passed.
- **Test records deleted** (2 users and 12 predictions before and after; nothing else removed):
  - `users` 6b26a4c2d561870ca450a7ec (qa_test_user@gmail.com)
  - `predictions` 6b26a4c7d561870ca450a7ee (the same user's scan)
  - `predictions` 6b26a4c7d561870ca450a7ed (the "anonymous" copy that `/predict` saved for that scan)
- **Motion:** Toggle Squash, Hold to Confirm (mouse, Enter, Space), Magnetic, Skeleton Handoff (no flash on a fast reply; Slow 4G on the map), Button to Progress (success and error), Velocity Tilt (markers stay clickable), Pulse to Confirm, Expand in place (Esc, outside click, focus return), Rubber Band (leaves chat and map alone) and Stage the Focus (Esc) work. With reduced motion, the physics effects are off. Without blur support, Stage the Focus still dims the page (checked in the CSS, not in such a browser).
- **Accessibility:** no AA contrast failures left in the states checked (light and dark), a visible focus ring on every Tab stop tried, and no unnamed icon buttons.
- **Languages:** all 8 at 1280px: no overflow or truncation, and each Indian script renders in its Noto Sans font.
- **Speed:** slowest click-to-paint 96ms. The only task over 50ms during an interaction was the first, cold "Detect disease" click (up to 75ms); it did not repeat.

### Lighthouse (desktop, local static server)

| Page | Performance | Accessibility | Best practices | SEO |
|---|---|---|---|---|
| Login | 100 | 100 | 88 | 90 |
| Dashboard | 96 | 100 | 100 | 90 |
| Leaf Scan | 100 | 100 | 100 | 90 |
| Pricing | 100 | 100 | 100 | 90 |

Dashboard: LCP 1.2s, CLS 0.04, blocking time 0ms. Login's 88 is a "blocks paste" flag on the one-time-code boxes; their handler spreads a pasted code across the boxes. SEO 90 is a missing meta description.

### Backend fixes still needed

1. `/predict` returns HTTP 200 when it fails (signup and login do too). Use 4xx/5xx.
2. The drone-scan fallback makes up results when a scan fails. It is labelled, but should be removed or put behind an explicit demo mode.
3. There is no delete-account endpoint. It needs to remove the user and their predictions, for the signed-in user only.
4. Password reset (and "Update password" in Settings) changes only the browser's copy, while saying it succeeded.
5. Password hashing in `api/security.py` is not wired in. Passwords are stored as base64 text, and login and `GET /api/users/{email}` send them back.
6. No authentication on `GET`/`PUT /api/users/{email}` or `/api/chat`, and CORS is open to every site.
7. Each leaf scan is saved twice (once by `/predict` as "anonymous", once by the page), so server totals are inflated.
8. Settings and profile changes are never sent to the server.

### Still open in the frontend

- **Phones and narrow windows:** the revamp is desktop-only (1280px minimum). The old pages had a breakpoint that hid the sidebar below 700px; the new ones scroll sideways instead.
- Many labels stay in English in the other 7 languages, and the translations are machine-written.
- "97.76%" and "0.098 s" are fixed figures, yet one is captioned "Real-time".
- The Pro pop-up says GPT-4 but the chatbot is Gemini. Drone Scan accepts 50 images; the Pro pop-up and pricing say 100. The pricing FAQ mentions Razorpay, which is not connected.
- Loading animations loop with 700 to 900ms cycles, left that way on purpose.
- Notification pop-ups can cover the top-right buttons for a few seconds. The bell's spoken name leaves out the unread count.
- Unminified and unused CSS/JS, and no favicon (a 404 in the console).

### Not checked

Real (non-headless) Chrome, other browsers, a screen reader, touch input, Google and Apple sign-in, and sending the one-time-code email.
