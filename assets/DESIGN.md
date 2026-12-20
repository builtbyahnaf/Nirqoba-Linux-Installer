# NIRQOBA Design System

Version 1.0.0

| Field | Value |
|---|---|
| Project | NIRQOBA, a programming language |
| Author | Muhammad Tahmid Ahnaf |
| GitHub | builtbyahnaf |
| Repository | https://github.com/builtbyahnaf/Project-Nirqoba |

This file is the single source of truth for the NIRQOBA identity. It is written for humans, coding agents and generative media tools.

## 0. Quick rules (read first)

1. MUST use the logo files in `logo/`. NEVER redraw, regenerate or "improve" the mark.
2. MUST style the wordmark as `NIRQOBΛ`: Jost Light (300), with the last letter set as Greek capital Lambda (U+039B) in Jura Medium (500).
3. MUST write the name as `NIRQOBA` or `Nirqoba` in plain text, code, URLs, file names, alt text and search metadata. The name is not case sensitive. Never type the Lambda there.
4. MUST use only the colors in section 3.
5. NEVER use em dashes in any NIRQOBA copy. Use a comma, colon, period or parentheses.
6. NEVER invent language features, syntax, benchmarks, version numbers or a pronunciation. If a fact is not provided, mark it `TBD`.

## 1. Brand foundation

The statements below are proposed from the mark. The author may revise them.

| Element | Definition |
|---|---|
| Idea | Four identical parts turning around one stable core |
| Personality | Precise, calm, modern, open |
| Voice | Clear, technical, friendly, no hype |
| Visual keywords | Rotation, symmetry, depth, flow |

### Voice examples

| Write | Avoid |
|---|---|
| "Install NIRQOBA from the repository." | "Unleash the revolutionary power of NIRQOBA!" |
| "This feature is experimental." | "Blazing fast and flawless." |
| "Error: missing value on line 4. Add a value after `=`." | "Oops! Something went wrong." |

The error line illustrates tone only. It does not define NIRQOBA syntax.

## 2. Logo

### Construction

- ViewBox: `-440 -440 880 880`, centered on `0,0`.
- Four petals share one master outline, rotated in exact 90 degree steps.
- The gap between neighbouring petals is a constant offset of 26 units.
- The core is a four way symmetric rounded diamond.
- Color order: blue top, purple right, blue bottom, purple left.

### Files

| File | Use |
|---|---|
| `logo/nirqoba-mark.svg` | Primary mark, full gradient, light backgrounds |
| `logo/nirqoba-mark-1024.png` | Raster upload for tools that reject SVG (transparent) |
| `logo/nirqoba-mark-flat.svg` | Print, embroidery, limited color |
| `logo/nirqoba-mark-on-dark.svg` | Dark backgrounds |
| `logo/nirqoba-mark-mono-navy.svg` | One color on light |
| `logo/nirqoba-mark-mono-white.svg` | One color on dark or photography |
| `logo/nirqoba-wordmark-light.svg`, `-dark.svg` | Wordmark only |
| `logo/nirqoba-lockup-light.svg`, `-dark.svg` | Mark and wordmark |

Wordmark and lockup SVGs use live text and load Jost and Jura from Google Fonts. Where web fonts are blocked (including SVG shown through an `img` tag, as on GitHub), they fall back to another font. Convert the text to outlines in a vector editor before using them as final assets.

### Usage

- Clear space: at least 1/8 of the mark width on every side.
- Minimum mark size: 24 px on screen, 8 mm in print. Below 48 px prefer the flat version.
- Lockup: mark left, wordmark right, optically centered, gap near 0.3 of the mark width.
- Do not rotate, stretch, recolor, outline, add shadows, reorder petal colors or close the gaps.
- Do not place the gradient mark on busy images or on dark navy. Use the on dark or mono version.

## 3. Color

| Token | Hex | Role |
|---|---|---|
| `abyss` | `#05184A` | Deepest shadow, dark surfaces |
| `abyss-bg` | `#00040C` | To be used for dark backgrounds |
| `core` | `#071D5C` | Center diamond, primary text on light |
| `navy` | `#0B246B` | Petal shadow, headers |
| `cobalt` | `#1C4AC2` | Primary actions and links on light |
| `azure` | `#2C6CF4` | Primary brand blue |
| `sky` | `#62B6FF` | Highlight, links on dark |
| `indigo` | `#22116E` | Purple fold shadow |
| `violet-deep` | `#3A1EA4` | Purple body |
| `violet` | `#5B35EC` | Primary accent |
| `iris` | `#7651FA` | Accent highlight |
| `lavender` | `#A094FF` | Soft accent, accents on dark |
| `paper` | `#FDFDFE` | Light background |
| `mist` | `#EEF0F8` | Light surface |
| `slate` | `#8791AD` | Dividers and large captions |
| `slate-ink` | `#555F7E` | Secondary text on light |

### Gradients

| Name | CSS |
|---|---|
| `blue` | `linear-gradient(135deg, #0B246B 0%, #1C4AC2 50%, #2C6CF4 80%, #62B6FF 100%)` |
| `violet` | `linear-gradient(135deg, #22116E 0%, #3A1EA4 35%, #5B35EC 65%, #A094FF 100%)` |
| `signature` | `linear-gradient(135deg, #1C4AC2 0%, #5B35EC 100%)` |

The logo files carry their own multi stop gradients. The gradients above are for layouts and must not be used to repaint the logo.

### Contrast (WCAG 2.x, computed)

| Text | Background | Ratio | Result |
|---|---|---|---|
| `core` | `paper` | 15.42:1 | AAA |
| `slate-ink` | `paper` | 6.21:1 | AA |
| `cobalt` | `paper` | 7.36:1 | AAA |
| `violet` | `paper` | 6.53:1 | AA |
| `paper` | `cobalt` | 7.36:1 | AAA |
| `paper` | `violet` | 6.53:1 | AA |
| `paper` | `abyss` | 16.71:1 | AAA |
| `sky` | `abyss` | 7.81:1 | AAA |
| `lavender` | `abyss` | 6.61:1 | AA |
| `azure` | `paper` | 4.53:1 | AA |
| `slate` | `paper` | 3.09:1 | Large text only |
| `iris` | `abyss` | 3.5:1 | Large text only |

### Proportion

About 60% `paper` or `abyss`, 25% blues, 10% violets, 5% highlights.

## 4. Typography

| Role | Font | Weight | Notes |
|---|---|---|---|
| Wordmark | Jost | 300 | Uppercase, tracking 0.16em |
| Wordmark Lambda | Jura | 500 | Only the final letter |
| Headings | Jost | 300 | Sentence case |
| Body | Jost | 400 | 16 px or larger, line height 1.6 |
| UI labels | Jost | 500 | 13 to 14 px |
| Code | JetBrains Mono | 400 | Suggested companion, replaceable |

Type scale in px: 13, 16, 20, 25, 31, 39, 49, 61.

```html
<span class="nq-wordmark" role="img" aria-label="NIRQOBA">NIRQOB<span class="lambda" aria-hidden="true">&#923;</span></span>
```

The class styles are in `tokens.css`. Jost and Jura are available on Google Fonts.

## 5. Layout, shape and motion

- Spacing scale in px: 4, 8, 12, 16, 24, 32, 48, 64, 96.
- Corner radius in px: 6 small, 12 medium, 24 large.
- Prefer generous empty space and one focal point per view.
- Motion: 150 ms feedback, 300 ms transitions, 900 ms logo reveal.
- Easing: `cubic-bezier(0.2, 0.8, 0.2, 1)`.
- Logo reveal: petals enter with a shared 90 degree rotation and settle exactly into the final artwork. The core fades in last. No bounce, no endless spin.
- Respect reduced motion settings.

## 6. Instructions for coding agents (including Antigravity)

1. Read this file and `tokens.json` before creating any UI, docs page or asset.
2. Keep this folder in the repository (suggested: `DESIGN.md` at the root, assets in `brand/`, with paths updated). Point your agent rules file at it.
3. Import `tokens.css` and use the `--nq-*` variables. Do not hard code new colors.
4. Light theme: background `paper`, surface `mist`, text `core`, secondary text `slate-ink`, primary `cobalt`, accent `violet`.
5. Dark theme: background `abyss`, surface `core`, text `paper`, links `sky`, accent `lavender`.
6. Suggested syntax highlighting on `abyss`: text `paper`, keywords `lavender`, functions and types `sky`, comments `slate`.
7. Give every logo image the alt text `NIRQOBA`.

Definition of done:

- [ ] Logo comes from `logo/`
- [ ] Only token colors are used
- [ ] Text contrast follows section 3
- [ ] Plain text spells NIRQOBA with a Latin A
- [ ] No em dashes
- [ ] No invented product claims

## 7. Instructions for generative media tools

General rule: generators distort logos and lettering. Generate backgrounds and motion without text, then composite the real logo files on top.

### Higgsfield (images and video)

- Start from `logo/nirqoba-mark-1024.png` as the reference or first frame where supported.
- Background plate prompt:

```text
Abstract background, deep navy #05184A, smooth flowing curved ribbons in cobalt #1C4AC2 and violet #5B35EC, soft sky blue #62B6FF highlights, four fold rotational composition, large calm empty center, clean studio gradient lighting, minimal, high resolution, no text, no logos
```

- Logo motion prompt:

```text
The supplied logo stays geometrically unchanged. Camera locked. A soft light sweeps across the four petals over 3 seconds, then holds still. Plain #FDFDFE background.
```

- Negative prompt:

```text
text, letters, watermark, warped logo, extra petals, merged petals, color shift, neon glow, lens flare, clutter, people
```

- Check every frame for petal count (4), even gaps and an unchanged core.

### HeyGen (presenter video)

- Add the colors from section 3 and upload `nirqoba-mark-1024.png` as the logo. Add Jost and Jura if custom fonts are supported on your plan.
- Background: solid `abyss-bg` or `paper`. Lower third: `core` bar, `paper` Jost text, thin `violet` rule.
- Logo placement: top left, inside a 5% safe margin.
- Presenter style: calm, direct, medium pace, no exaggerated gestures.
- Pronunciation of NIRQOBA: `Neer-ko-bah` by the author. Set it in the pronunciation settings before publishing.
- Script opener: "This is NIRQOBA, a programming language by Muhammad Tahmid Ahnaf."
- Captions must spell `NIRQOBA` with a Latin A.

## 8. Layout recipes

| Asset | Size (px) | Recipe |
|---|---|---|
| GitHub social preview | 1280 x 640 | `abyss` background, on dark lockup centered |
| Avatar | 512 x 512 | Mark at 76% width on `paper` |
| Favicon | 32 x 32 | Flat mark |
| Video title card | 1920 x 1080 | Lockup centered, one line of Jost 300 below |
| Docs header | Full width | Lockup left, links right |

## 9. Open items

- Pronunciation: TBD
- Tagline: TBD
- License for brand assets: TBD
- Outlined wordmark files: TBD
