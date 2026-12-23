#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

// =============================================================================
// Nirqoba Linux Installer - X11 + Cairo UI
// Pixel-matched Linux counterpart of windows_installer/src/installer_main.cpp:
// 1550x850 frameless dark-navy wizard, sidebar, custom title bar, five pages,
// footer buttons, slide transitions, and a cancellable installation worker.
// =============================================================================

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/cursorfont.h>
#include <X11/keysym.h>
#include <cairo/cairo.h>
#include <cairo/cairo-xlib.h>

// X11/X.h defines these as macros; the UI uses them as ordinary enum/colour
// identifiers (Page::None, Color::Success, ...).
#ifdef None
#undef None
#endif
#ifdef Success
#undef Success
#endif

#include <dirent.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "embedded_assets.hpp"
#include "installer_engine.hpp"
#include "installer_sanity.hpp"
#include "payload_reader.hpp"
#include "text_renderer.hpp"

namespace {

using namespace nirqo;
using namespace nirqo::ui;
namespace installer = nirqo::installer;
using namespace nirqo::installer;

// X11's None/Success macros are undefined above because they collide with
// scoped enum/colour names; restore the values as ordinary constants for the
// Xlib calls that use them (Atom None = 0, Success = 0).
constexpr unsigned long None = 0L;
constexpr int Success = 0;

// ---------------------------------------------------------------------------
// Constants and palette (identical to the Windows installer)
// ---------------------------------------------------------------------------
constexpr int kWindowW = 1550;
constexpr int kWindowH = 850;
constexpr int kSidebarW = 300;
constexpr int kTitlebarH = 52;

namespace Color {
// NIRQOBA brand tokens (assets/DESIGN.md, section 3).
constexpr uint32_t Abyss = 0x05184A;
constexpr uint32_t AbyssBg = 0x00040C;
constexpr uint32_t Core = 0x071D5C;
constexpr uint32_t Navy = 0x0B246B;
constexpr uint32_t Cobalt = 0x1C4AC2;
constexpr uint32_t Azure = 0x2C6CF4;
constexpr uint32_t Sky = 0x62B6FF;
constexpr uint32_t Indigo = 0x22116E;
constexpr uint32_t VioletDeep = 0x3A1EA4;
constexpr uint32_t Violet = 0x5B35EC;
constexpr uint32_t Iris = 0x7651FA;
constexpr uint32_t Lavender = 0xA094FF;
constexpr uint32_t Paper = 0xFDFDFE;
constexpr uint32_t Mist = 0xEEF0F8;
constexpr uint32_t Slate = 0x8791AD;
constexpr uint32_t SlateInk = 0x555F7E;

// Semantic roles for the dark installer theme (DESIGN.md section 6).
constexpr uint32_t Background = Abyss;
constexpr uint32_t Panel = AbyssBg;
constexpr uint32_t Surface = Core;
constexpr uint32_t SurfaceLight = Navy;
constexpr uint32_t White = Paper;
constexpr uint32_t TextPrimary = Paper;
constexpr uint32_t TextSecondary = Slate;
constexpr uint32_t TextMuted = Slate;
constexpr uint32_t Accent = Lavender;
constexpr uint32_t AccentHover = Iris;
constexpr uint32_t AccentBorder = Navy;
constexpr uint32_t Separator = Navy;
constexpr uint32_t ProgressBg = Core;
constexpr uint32_t Success = Sky;
}  // namespace Color

enum class Page {
    Welcome = 0,
    License,
    Options,
    Installing,
    Finish,
    Count,
};

enum class ButtonId {
    None = 0,
    Next,
    Back,
    Cancel,
    Browse,
    ModalConfirm,
    ModalCancel,
};

enum class ModalType {
    None,
    Info,
    Error,
    Confirm,
    Folder,
};

struct Rect {
    double l = 0, t = 0, r = 0, b = 0;
    bool contains(double x, double y) const {
        return x >= l && x < r && y >= t && y < b;
    }
    double width() const { return r - l; }
    double height() const { return b - t; }
};

struct WorkerEvent {
    enum class Type { Progress, Complete, Error, Cancelled };
    Type type = Type::Progress;
    int percent = 0;
    std::string text;
};

struct ModalState {
    ModalType type = ModalType::None;
    std::string title;
    std::string message;
    std::string confirmLabel = "OK";
    std::string cancelLabel;
    bool showCancel = false;
    std::function<void()> onConfirm;
};

struct FolderEntry {
    std::string name;
    bool isParent = false;
};

struct LicenseMetrics {
    double trackL = 0, trackR = 0, trackT = 0, trackB = 0;
    double thumbT = 0, thumbB = 0;
    bool hasThumb = false;
};

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------
class InstallerApp {
public:
    InstallerApp() = default;
    ~InstallerApp();

    InstallerApp(const InstallerApp&) = delete;
    InstallerApp& operator=(const InstallerApp&) = delete;

    bool Initialize(const PayloadView& payload, const std::string& source,
                    std::string& out_error);
    void Run();

    // Geometry helpers (public for self-tests of layout math).
    static Rect NextButtonRect() { return {kWindowW - 32.0 - 144.0, kWindowH - 84.0 + 15.0,
                                           kWindowW - 32.0, kWindowH - 84.0 + 15.0 + 54.0}; }
    static Rect BackButtonRect() { return {kWindowW - 32.0 - 2.0 * 144.0 - 16.0, kWindowH - 84.0 + 15.0,
                                           kWindowW - 32.0 - 144.0 - 16.0, kWindowH - 84.0 + 15.0 + 54.0}; }
    static Rect CancelButtonRect() { return {kSidebarW + 32.0, kWindowH - 84.0 + 15.0,
                                             kSidebarW + 32.0 + 112.0, kWindowH - 84.0 + 15.0 + 54.0}; }
    static Rect BrowseButtonRect() { return {kWindowW - 40.0 - 154.0 + 12.0, kTitlebarH + 32.0 + 120.0 + 42.0,
                                             kWindowW - 40.0 - 154.0 + 12.0 + 132.0,
                                             kTitlebarH + 32.0 + 120.0 + 42.0 + 54.0}; }
    static void OptionCardRect(int index, Rect& out) {
        const double l = kSidebarW + 40.0;
        const double r = kWindowW - 40.0;
        const double editB = (kTitlebarH + 32.0) + 120.0 + 42.0 + 52.0;
        const double optT = editB + 44.0;
        const double card1T = optT + 46.0;
        const double cardH = 88.0;
        if (index == 1) {
            out = {l, card1T, r, card1T + cardH};
        } else {
            out = {l, card1T + cardH + 16.0, r, card1T + cardH + 16.0 + cardH};
        }
    }

private:
    // --- Setup / lifecycle ---
    bool InitX11(std::string& out_error);
    void Cleanup();
    void LoadLogo();
    cairo_surface_t* GetLogoCached(int px);
    void UpdateLicenseLayout();
    void UpdateWelcomeLayout();
    bool CaretBlinkOn() const;

    // --- Worker plumbing ---
    void PushWorkerEvent(WorkerEvent event);
    void ProcessWorkerEvents();
    void LaunchWorker();

    // --- State transitions ---
    void GoNext();
    void GoPrev();
    void StartInstallation();
    void StartTransition();
    void RequestClose();
    void BeginCancelAndClose();
    void CloseWindowNow();

    // --- Modals / folder browser ---
    void ShowMessageModal(ModalType type, const std::string& title,
                          const std::string& message,
                          const std::string& confirmLabel,
                          std::function<void()> on_confirm);
    void ShowConfirmModal(const std::string& title, const std::string& message,
                          const std::string& confirmLabel,
                          const std::string& cancelLabel,
                          std::function<void()> on_confirm);
    void CloseModal();
    void OpenFolderBrowser();
    void RefreshFolderEntries();
    void NavigateFolder(const std::string& path);
    bool GetFolderLayout(Rect& panel, Rect& list, Rect& confirm, Rect& cancel) const;
    int FolderVisibleRows(const Rect& list) const;
    void HandleModalClick(double x, double y);
    void HandleModalMotion(double x, double y);

    // --- Path editing ---
    void SetInstallPath(const std::string& path);
    void ToggleAddToPath();
    void TogglePerUser();
    size_t PathSelectionStart() const { return std::min(pathCaret_, pathAnchor_); }
    size_t PathSelectionEnd() const { return std::max(pathCaret_, pathAnchor_); }
    void ClearPathSelection();
    void DeletePathSelection();
    void InsertPathText(const std::string& text);
    void BackspacePath();
    void DeletePathForward();
    void MovePathCaret(size_t new_pos, bool extend_selection);
    void MovePathWord(bool left, bool extend_selection);
    void CopyPathSelection(bool cut);
    void RequestClipboardPaste();
    void EnsurePathCaretVisible();
    size_t HitTestPath(double x) const;
    double PathCaretX(size_t byte_pos) const;

    // --- Input ---
    void HandleEvent(XEvent& ev);
    void OnButtonPress(const XButtonEvent& ev);
    void OnButtonRelease(const XButtonEvent& ev);
    void OnMotion(const XMotionEvent& ev);
    void OnLeave();
    void OnKeyPress(const XKeyEvent& ev);
    void OnWheel(int button, double x, double y);
    void OnSelectionRequest(const XSelectionRequestEvent& ev);
    void OnSelectionNotify(const XSelectionEvent& ev);
    void ExecuteButton(ButtonId id);
    bool IsButtonEnabled(ButtonId id) const;
    std::string NextButtonLabel() const;
    std::string CancelButtonLabel() const;
    Rect ButtonRect(ButtonId id) const;
    void SetCursor(Cursor shape);
    void UpdateHoverCursor();

    // --- Tick / drawing ---
    void Tick(double dt);
    void Render();
    void DrawSidebar();
    void DrawTitleBar();
    void DrawPageWelcome();
    void DrawPageLicense();
    void DrawPageOptions();
    void DrawOptionCard(int cardIndex, bool isChecked, bool isHovered,
                        const std::string& title, const std::string& subtitle,
                        const std::string& badgeText, int iconType);
    void DrawPageInstalling();
    void DrawPageFinish();
    void DrawButtonBar();
    void DrawButtons();
    void DrawButton(const Rect& rect, const std::string& label, bool primary,
                    bool disabled, bool hovered, bool pressed, double radius = 6.0,
                    double font_size = 18.0);
    void DrawLogo(double cx, double cy, double scale);
    void DrawPathEditor();
    void DrawBrowseButton();
    void DrawLicenseText();
    void DrawModal();
    void DrawFolderModal();
    LicenseMetrics GetLicenseMetrics() const;
    void ClampLicenseScroll();

    // --- X11 / Cairo ---
    Display* dpy_ = nullptr;
    int screen_ = 0;
    Window win_ = 0;
    Window root_ = 0;
    Visual* visual_ = nullptr;
    Colormap colormap_ = 0;
    XIM xim_ = nullptr;
    XIC xic_ = nullptr;
    Cursor cursorArrow_ = 0;
    Cursor cursorHand_ = 0;
    Cursor cursorText_ = 0;
    Cursor cursorMove_ = 0;
    Cursor currentCursor_ = 0;
    Atom wmDelete_ = 0;
    Atom clipboardAtom_ = 0;
    Atom utf8Atom_ = 0;
    Atom targetsAtom_ = 0;
    Atom textAtom_ = 0;
    Atom textPlainAtom_ = 0;
    Atom textPlainUtf8Atom_ = 0;
    Atom propertyAtom_ = 0;

    cairo_surface_t* xlibSurface_ = nullptr;
    cairo_t* xlibCr_ = nullptr;
    cairo_surface_t* backBuffer_ = nullptr;
    cairo_t* cr_ = nullptr;
    cairo_surface_t* logoSurface_ = nullptr;
    std::unordered_map<int, cairo_surface_t*> logoCache_;
    std::unique_ptr<TextRenderer> text_;

    // --- Payload / state ---
    PayloadView payload_;
    std::string payloadSource_;
    Page page_ = Page::Welcome;
    double progress_ = 0.0;
    double animT_ = 0.0;
    double transition_ = 1.0;
    bool installing_ = false;
    bool cancelRequested_ = false;
    std::string installPath_;
    std::string defaultAllPath_ = "/opt/nirqoba";
    std::string defaultUserPath_;
    bool perUserInstall_ = false;
    bool addToPath_ = true;
    std::string statusText_ = "Preparing installation...";
    std::string licenseText_;
    std::vector<std::string> licenseLines_;
    double licenseLineHeight_ = 20.0;
    std::vector<std::string> welcomeLines_;
    double licenseScroll_ = 0.0;
    double licenseScrollMax_ = 0.0;
    bool licenseThumbDrag_ = false;
    double licenseDragGrab_ = 0.0;

    // --- Input / hover state ---
    ButtonId hoveredButton_ = ButtonId::None;
    ButtonId pressedButton_ = ButtonId::None;
    bool hoverClose_ = false;
    bool hoverMin_ = false;
    int hoverOptCard_ = 0;
    bool draggingWindow_ = false;
    double dragOffsetX_ = 0.0;
    double dragOffsetY_ = 0.0;
    double mouseX_ = -1.0;
    double mouseY_ = -1.0;
    bool pathFocus_ = false;
    std::string pathBuffer_;
    size_t pathCaret_ = 0;
    size_t pathAnchor_ = 0;
    double pathScroll_ = 0.0;
    Clock::time_point lastCaretActivity_ = Clock::now();
    bool caretBlinkVisible_ = true;
    std::string clipboard_;

    // --- Modal state ---
    ModalState modal_;
    bool modalHoverConfirm_ = false;
    bool modalHoverCancel_ = false;
    std::string folderCwd_;
    std::vector<FolderEntry> folderEntries_;
    std::string folderMessage_;
    double folderScroll_ = 0.0;
    int folderHoverRow_ = -1;

    // --- Worker ---
    std::thread worker_;
    std::mutex workerMutex_;
    std::deque<WorkerEvent> workerEvents_;
    std::atomic<bool> cancelFlag_{false};

    // --- Loop ---
    bool running_ = false;
    bool dirty_ = true;
    Clock::time_point lastTick_ = Clock::now();
};

// ==== IMPLEMENTATION ====
namespace {

struct PngMemoryReader {
    const unsigned char* data = nullptr;
    size_t size = 0;
    size_t offset = 0;
};

cairo_status_t ReadPngFromMemory(void* closure, unsigned char* out,
                                 unsigned int length) {
    auto* reader = static_cast<PngMemoryReader*>(closure);
    if (reader->offset + length > reader->size) {
        return CAIRO_STATUS_READ_ERROR;
    }
    std::memcpy(out, reader->data + reader->offset, length);
    reader->offset += length;
    return CAIRO_STATUS_SUCCESS;
}

std::string ParentDir(const std::string& path) {
    if (path.empty()) return {};
    std::string norm = path;
    while (norm.size() > 1 && norm.back() == '/') norm.pop_back();
    if (norm == "/") return "/";
    const size_t pos = norm.rfind('/');
    if (pos == std::string::npos) return {};
    if (pos == 0) return "/";
    return norm.substr(0, pos);
}

bool IsExistingDirectory(const std::string& path) {
    struct stat st {};
    return !path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string ToLowerAscii(std::string value) {
    for (char& ch : value) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return value;
}

size_t NextUtf8Position(const std::string& text, size_t pos) {
    if (pos >= text.size()) return text.size();
    unsigned char c = static_cast<unsigned char>(text[pos]);
    size_t step = 1;
    if ((c & 0xE0) == 0xC0) step = 2;
    else if ((c & 0xF0) == 0xE0) step = 3;
    else if ((c & 0xF8) == 0xF0) step = 4;
    if (pos + step > text.size()) step = 1;
    return pos + step;
}

size_t PrevUtf8Position(const std::string& text, size_t pos) {
    if (pos == 0) return 0;
    size_t p = pos - 1;
    while (p > 0 && (static_cast<unsigned char>(text[p]) & 0xC0) == 0x80) {
        --p;
    }
    return p;
}

// Creates a vertical linear gradient with evenly spaced stops.
cairo_pattern_t* MakeVerticalGradient(double y0, double y1,
                                      const std::vector<std::pair<double, uint32_t>>& stops) {
    cairo_pattern_t* pattern = cairo_pattern_create_linear(0.0, y0, 0.0, y1);
    for (const auto& stop : stops) {
        const uint32_t rgb = stop.second;
        cairo_pattern_add_color_stop_rgb(
            pattern, stop.first,
            static_cast<double>((rgb >> 16) & 0xFF) / 255.0,
            static_cast<double>((rgb >> 8) & 0xFF) / 255.0,
            static_cast<double>(rgb & 0xFF) / 255.0);
    }
    return pattern;
}

cairo_pattern_t* MakeHorizontalGradient(double x0, double x1,
                                        const std::vector<std::pair<double, uint32_t>>& stops) {
    cairo_pattern_t* pattern = cairo_pattern_create_linear(x0, 0.0, x1, 0.0);
    for (const auto& stop : stops) {
        const uint32_t rgb = stop.second;
        cairo_pattern_add_color_stop_rgb(
            pattern, stop.first,
            static_cast<double>((rgb >> 16) & 0xFF) / 255.0,
            static_cast<double>((rgb >> 8) & 0xFF) / 255.0,
            static_cast<double>(rgb & 0xFF) / 255.0);
    }
    return pattern;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

InstallerApp::~InstallerApp() { Cleanup(); }

bool InstallerApp::Initialize(const PayloadView& payload, const std::string& source,
                              std::string& out_error) {
    out_error.clear();
    payload_ = payload;
    payloadSource_ = source;

    defaultUserPath_ = GetDefaultInstallRoot(true);
    perUserInstall_ = !IsElevated();
    addToPath_ = true;
    installPath_ = perUserInstall_ ? defaultUserPath_ : defaultAllPath_;
    pathBuffer_ = installPath_;
    pathCaret_ = pathAnchor_ = pathBuffer_.size();
    statusText_ = "Preparing installation...";

    licenseText_.assign(reinterpret_cast<const char*>(assets::kLicenseText),
                        assets::kLicenseSize);

    if (!InitX11(out_error)) return false;

    text_ = std::make_unique<TextRenderer>(
        assets::kFontLight, assets::kFontLightSize,
        assets::kFontRegular, assets::kFontRegularSize,
        assets::kFontSemiBold, assets::kFontSemiBoldSize,
        assets::kFontWordmarkLambda, assets::kFontWordmarkLambdaSize);
    if (!text_->ok()) {
        out_error = "Failed to initialize embedded brand fonts.";
        return false;
    }
    LoadLogo();
    UpdateLicenseLayout();
    UpdateWelcomeLayout();
    return true;
}

bool InstallerApp::InitX11(std::string& out_error) {
    out_error.clear();
    dpy_ = XOpenDisplay(nullptr);
    if (!dpy_) {
        const char* display = std::getenv("DISPLAY");
        out_error = "Cannot open X11 display";
        if (display && *display) out_error += std::string(" '") + display + "'";
        out_error += ". Nirqoba Setup needs a graphical X11 desktop session.";
        return false;
    }
    screen_ = DefaultScreen(dpy_);
    root_ = RootWindow(dpy_, screen_);
    visual_ = DefaultVisual(dpy_, screen_);
    colormap_ = DefaultColormap(dpy_, screen_);

    const int screenW = DisplayWidth(dpy_, screen_);
    const int screenH = DisplayHeight(dpy_, screen_);
    const int winX = std::max(0, (screenW - kWindowW) / 2);
    const int winY = std::max(0, (screenH - kWindowH) / 2);

    XSetWindowAttributes attrs {};
    attrs.background_pixel = Color::Background;
    attrs.border_pixel = 0;
    attrs.colormap = colormap_;
    attrs.event_mask = ExposureMask | StructureNotifyMask | KeyPressMask |
                       ButtonPressMask | ButtonReleaseMask | PointerMotionMask |
                       LeaveWindowMask | FocusChangeMask | PropertyChangeMask;
    win_ = XCreateWindow(dpy_, root_, winX, winY, kWindowW, kWindowH, 0,
                         DefaultDepth(dpy_, screen_), InputOutput, visual_,
                         CWBackPixel | CWBorderPixel | CWColormap | CWEventMask,
                         &attrs);
    if (!win_) {
        out_error = "Failed to create the X11 installer window.";
        return false;
    }

    utf8Atom_ = XInternAtom(dpy_, "UTF8_STRING", False);
    clipboardAtom_ = XInternAtom(dpy_, "CLIPBOARD", False);
    targetsAtom_ = XInternAtom(dpy_, "TARGETS", False);
    textAtom_ = XInternAtom(dpy_, "TEXT", False);
    textPlainAtom_ = XInternAtom(dpy_, "text/plain", False);
    textPlainUtf8Atom_ = XInternAtom(dpy_, "text/plain;charset=utf-8", False);
    propertyAtom_ = XInternAtom(dpy_, "NIRQOBA_CLIPBOARD_DATA", False);
    wmDelete_ = XInternAtom(dpy_, "WM_DELETE_WINDOW", False);

    XStoreName(dpy_, win_, "Nirqoba Setup");
    Atom netWmName = XInternAtom(dpy_, "_NET_WM_NAME", False);
    XChangeProperty(dpy_, win_, netWmName, utf8Atom_, 8, PropModeReplace,
                    reinterpret_cast<const unsigned char*>("Nirqoba Setup"), 13);
    XClassHint classHint {};
    classHint.res_name = const_cast<char*>("nirqoba-setup");
    classHint.res_class = const_cast<char*>("NirqobaSetup");
    XSetClassHint(dpy_, win_, &classHint);

    XSizeHints* sizeHints = XAllocSizeHints();
    if (sizeHints) {
        sizeHints->flags = PMinSize | PMaxSize;
        sizeHints->min_width = kWindowW;
        sizeHints->max_width = kWindowW;
        sizeHints->min_height = kWindowH;
        sizeHints->max_height = kWindowH;
        XSetWMNormalHints(dpy_, win_, sizeHints);
        XFree(sizeHints);
    }

    XWMHints* wmHints = XAllocWMHints();
    if (wmHints) {
        wmHints->flags = InputHint | StateHint;
        wmHints->input = True;
        wmHints->initial_state = NormalState;
        XSetWMHints(dpy_, win_, wmHints);
        XFree(wmHints);
    }

    // Ask the window manager to omit server-side decorations: the installer
    // draws its own title bar, exactly like the frameless Windows build.
    Atom motifHints = XInternAtom(dpy_, "_MOTIF_WM_HINTS", False);
    if (motifHints != None) {
        unsigned long hints[5] = {2UL /* MWM_HINTS_DECORATIONS */, 0UL, 0UL, 0UL, 0UL};
        XChangeProperty(dpy_, win_, motifHints, motifHints, 32, PropModeReplace,
                        reinterpret_cast<const unsigned char*>(hints), 5);
    }

    XSetWMProtocols(dpy_, win_, &wmDelete_, 1);

    cursorArrow_ = XCreateFontCursor(dpy_, XC_left_ptr);
    cursorHand_ = XCreateFontCursor(dpy_, XC_hand2);
    cursorText_ = XCreateFontCursor(dpy_, XC_xterm);
    cursorMove_ = XCreateFontCursor(dpy_, XC_fleur);
    currentCursor_ = cursorArrow_;
    XDefineCursor(dpy_, win_, cursorArrow_);

    xlibSurface_ = cairo_xlib_surface_create(dpy_, win_, visual_, kWindowW, kWindowH);
    if (cairo_surface_status(xlibSurface_) != CAIRO_STATUS_SUCCESS) {
        out_error = "Failed to create the Cairo X11 drawing surface.";
        return false;
    }
    xlibCr_ = cairo_create(xlibSurface_);
    backBuffer_ = cairo_image_surface_create(CAIRO_FORMAT_RGB24, kWindowW, kWindowH);
    if (cairo_surface_status(backBuffer_) != CAIRO_STATUS_SUCCESS) {
        out_error = "Failed to allocate the Cairo back buffer.";
        return false;
    }
    cr_ = cairo_create(backBuffer_);

    // Optional XIM/XIC for UTF-8 text entry in the installation path field.
    // Failure is non-fatal: XLookupString still handles ASCII input.
    xim_ = XOpenIM(dpy_, nullptr, nullptr, nullptr);
    if (xim_) {
        xic_ = XCreateIC(xim_, XNInputStyle,
                         static_cast<XIMStyle>(XIMPreeditNothing | XIMStatusNothing),
                         XNClientWindow, win_, XNFocusWindow, win_, nullptr);
    }

    XMapWindow(dpy_, win_);
    XFlush(dpy_);
    if (xic_) XSetICFocus(xic_);
    return true;
}

void InstallerApp::Cleanup() {
    if (worker_.joinable()) {
        cancelFlag_.store(true);
        worker_.join();
    }
    if (xic_) {
        XDestroyIC(xic_);
        xic_ = nullptr;
    }
    if (xim_) {
        XCloseIM(xim_);
        xim_ = nullptr;
    }
    if (cr_) {
        cairo_destroy(cr_);
        cr_ = nullptr;
    }
    if (backBuffer_) {
        cairo_surface_destroy(backBuffer_);
        backBuffer_ = nullptr;
    }
    if (xlibCr_) {
        cairo_destroy(xlibCr_);
        xlibCr_ = nullptr;
    }
    if (xlibSurface_) {
        cairo_surface_destroy(xlibSurface_);
        xlibSurface_ = nullptr;
    }
    for (auto& cached : logoCache_) {
        if (cached.second) cairo_surface_destroy(cached.second);
    }
    logoCache_.clear();
    if (logoSurface_) {
        cairo_surface_destroy(logoSurface_);
        logoSurface_ = nullptr;
    }
    text_.reset();
    if (dpy_) {
        if (cursorArrow_) XFreeCursor(dpy_, cursorArrow_);
        if (cursorHand_) XFreeCursor(dpy_, cursorHand_);
        if (cursorText_) XFreeCursor(dpy_, cursorText_);
        if (cursorMove_) XFreeCursor(dpy_, cursorMove_);
        if (win_) XDestroyWindow(dpy_, win_);
        XCloseDisplay(dpy_);
        dpy_ = nullptr;
        win_ = 0;
    }
}

void InstallerApp::LoadLogo() {
    for (auto& cached : logoCache_) {
        if (cached.second) cairo_surface_destroy(cached.second);
    }
    logoCache_.clear();
    if (logoSurface_) {
        cairo_surface_destroy(logoSurface_);
        logoSurface_ = nullptr;
    }
    PngMemoryReader reader{assets::kLogoPng, assets::kLogoPngSize, 0};
    logoSurface_ = cairo_image_surface_create_from_png_stream(ReadPngFromMemory, &reader);
    if (cairo_surface_status(logoSurface_) != CAIRO_STATUS_SUCCESS) {
        cairo_surface_destroy(logoSurface_);
        logoSurface_ = nullptr;
        return;
    }
    // Downscale the embedded master once so per-size cached copies are cheap
    // to produce without high-quality filtering on every frame.
    const int src_w = cairo_image_surface_get_width(logoSurface_);
    const int src_h = cairo_image_surface_get_height(logoSurface_);
    constexpr int kLogoBasePx = 320;
    if (src_w > kLogoBasePx || src_h > kLogoBasePx) {
        const double factor = std::min(kLogoBasePx / static_cast<double>(src_w),
                                       kLogoBasePx / static_cast<double>(src_h));
        const int new_w = std::max(1, static_cast<int>(std::lround(src_w * factor)));
        const int new_h = std::max(1, static_cast<int>(std::lround(src_h * factor)));
        cairo_surface_t* scaled =
            cairo_image_surface_create(CAIRO_FORMAT_ARGB32, new_w, new_h);
        if (cairo_surface_status(scaled) == CAIRO_STATUS_SUCCESS) {
            cairo_t* cr = cairo_create(scaled);
            cairo_scale(cr, new_w / static_cast<double>(src_w),
                        new_h / static_cast<double>(src_h));
            cairo_set_source_surface(cr, logoSurface_, 0.0, 0.0);
            cairo_pattern_t* pattern = cairo_get_source(cr);
            cairo_pattern_set_filter(pattern, CAIRO_FILTER_BEST);
            cairo_pattern_set_extend(pattern, CAIRO_EXTEND_PAD);
            cairo_paint(cr);
            cairo_destroy(cr);
            cairo_surface_flush(scaled);
            cairo_surface_destroy(logoSurface_);
            logoSurface_ = scaled;
        } else {
            cairo_surface_destroy(scaled);
        }
    }
}

cairo_surface_t* InstallerApp::GetLogoCached(int px) {
    if (px < 1) px = 1;
    auto found = logoCache_.find(px);
    if (found != logoCache_.end()) return found->second;
    if (!logoSurface_) return nullptr;
    const double src_w = static_cast<double>(cairo_image_surface_get_width(logoSurface_));
    const double src_h = static_cast<double>(cairo_image_surface_get_height(logoSurface_));
    if (src_w <= 0.0 || src_h <= 0.0) return nullptr;
    const double factor = std::min(static_cast<double>(px) / src_w,
                                   static_cast<double>(px) / src_h);
    const int out_w = std::max(1, static_cast<int>(std::lround(src_w * factor)));
    const int out_h = std::max(1, static_cast<int>(std::lround(src_h * factor)));
    cairo_surface_t* surface =
        cairo_image_surface_create(CAIRO_FORMAT_ARGB32, out_w, out_h);
    if (cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS) {
        cairo_surface_destroy(surface);
        return nullptr;
    }
    cairo_t* cr = cairo_create(surface);
    cairo_scale(cr, out_w / src_w, out_h / src_h);
    cairo_set_source_surface(cr, logoSurface_, 0.0, 0.0);
    cairo_pattern_t* pattern = cairo_get_source(cr);
    cairo_pattern_set_filter(pattern, CAIRO_FILTER_BEST);
    cairo_pattern_set_extend(pattern, CAIRO_EXTEND_PAD);
    cairo_paint(cr);
    cairo_destroy(cr);
    cairo_surface_flush(surface);
    logoCache_.emplace(px, surface);
    return surface;
}

void InstallerApp::UpdateWelcomeLayout() {
    welcomeLines_.clear();
    if (!text_) return;
    const double cL = kSidebarW + 64.0;
    const double cR = kWindowW - 64.0;
    const char* const welcomeText =
        "Nirqoba is an ambitious general-purpose programming language exploring a unified approach to systems programming, "
        "machine learning, scientific computing, and general-purpose development with an emphasis on readability, performance, and developer experience."
        " Click on Next to continue.";
    welcomeLines_ = text_->wrap_lines(FontWeight::Regular, 22.0, welcomeText,
                                      (cR - 36.0) - (cL + 36.0));
}

bool InstallerApp::CaretBlinkOn() const {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             Clock::now() - lastCaretActivity_)
                             .count();
    return (elapsed % 1060) < 530;
}

void InstallerApp::UpdateLicenseLayout() {
    // Matches the native Windows licence edit control:
    // control rect = [cL+14, cR-14] x [cT+120, WINDOW_H-112]; internal margins
    // are 16 px left/right and WS_VSCROLL consumes 17 px on the right.
    const double textL = 340.0 + 14.0 + 16.0;
    const double textR = 1510.0 - 14.0 - 17.0 - 16.0;
    const double viewH = (kWindowH - 112.0) - (84.0 + 120.0);
    if (text_) {
        licenseLines_ = text_->wrap_lines(FontWeight::Regular, 16.0, licenseText_,
                                          textR - textL);
        licenseLineHeight_ = text_->line_height(FontWeight::Regular, 16.0);
    }
    const double contentH =
        static_cast<double>(licenseLines_.size()) * licenseLineHeight_;
    licenseScrollMax_ = std::max(0.0, contentH - viewH);
    ClampLicenseScroll();
}

void InstallerApp::ClampLicenseScroll() {
    if (licenseScroll_ < 0.0) licenseScroll_ = 0.0;
    if (licenseScroll_ > licenseScrollMax_) licenseScroll_ = licenseScrollMax_;
}

// ---------------------------------------------------------------------------
// Worker plumbing
// ---------------------------------------------------------------------------

void InstallerApp::PushWorkerEvent(WorkerEvent event) {
    std::lock_guard<std::mutex> lock(workerMutex_);
    workerEvents_.push_back(std::move(event));
}

void InstallerApp::LaunchWorker() {
    if (worker_.joinable()) worker_.join();
    cancelFlag_.store(false);

    installer::InstallOptions options;
    options.install_root = installPath_;
    options.add_to_path = addToPath_;
    options.per_user = perUserInstall_;
    options.version = assets::kVersion;
    options.run_sanity_check = true;

    worker_ = std::thread([this, options]() {
        // Preserve the brief "Preparing installation..." beat from the Windows
        // installer while still responding promptly to cancellation.
        for (int i = 0; i < 25; ++i) {
            if (cancelFlag_.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (cancelFlag_.load()) {
            WorkerEvent ev;
            ev.type = WorkerEvent::Type::Cancelled;
            PushWorkerEvent(std::move(ev));
            return;
        }

        auto onProgress = [this](int percent, const std::string& status) {
            WorkerEvent ev;
            ev.type = WorkerEvent::Type::Progress;
            ev.percent = percent;
            ev.text = status;
            if (ev.text.size() > 240) {
                ev.text = "Extracting ..." + ev.text.substr(ev.text.size() - 220);
            }
            PushWorkerEvent(std::move(ev));
        };
        auto isCancelled = [this]() { return cancelFlag_.load(); };

        std::string error;
        const installer::InstallOutcome outcome =
            installer::InstallNirqoba(payload_.data, payload_.size, options,
                                    onProgress, isCancelled, error);
        WorkerEvent ev;
        if (outcome == installer::InstallOutcome::Completed) {
            ev.type = WorkerEvent::Type::Complete;
        } else if (outcome == installer::InstallOutcome::Cancelled) {
            ev.type = WorkerEvent::Type::Cancelled;
        } else {
            ev.type = WorkerEvent::Type::Error;
            ev.text = error.empty() ? "Failed to extract installer payload." : error;
        }
        PushWorkerEvent(std::move(ev));
    });
}

void InstallerApp::ProcessWorkerEvents() {
    std::deque<WorkerEvent> events;
    {
        std::lock_guard<std::mutex> lock(workerMutex_);
        events.swap(workerEvents_);
    }
    for (WorkerEvent& ev : events) {
        switch (ev.type) {
            case WorkerEvent::Type::Progress:
                if (!cancelRequested_) {
                    progress_ = std::max(0.0, std::min(1.0,
                        static_cast<double>(ev.percent) / 100.0));
                    if (!ev.text.empty()) statusText_ = ev.text;
                    dirty_ = true;
                }
                break;
            case WorkerEvent::Type::Complete:
                progress_ = 1.0;
                installing_ = false;
                cancelRequested_ = false;
                if (worker_.joinable()) worker_.join();
                page_ = Page::Finish;
                StartTransition();
                dirty_ = true;
                break;
            case WorkerEvent::Type::Error: {
                installing_ = false;
                cancelRequested_ = false;
                if (worker_.joinable()) worker_.join();
                page_ = Page::Options;
                progress_ = 0.0;
                pathFocus_ = false;
                const std::string message =
                    ev.text.empty() ? "The installation failed unexpectedly." : ev.text;
                ShowMessageModal(ModalType::Error, "Installation Error", message, "OK", nullptr);
                dirty_ = true;
                break;
            }
            case WorkerEvent::Type::Cancelled:
                installing_ = false;
                cancelRequested_ = false;
                if (worker_.joinable()) worker_.join();
                running_ = false;
                break;
        }
        if (!running_) break;
    }
}

// ---------------------------------------------------------------------------
// Page transitions and window lifecycle
// ---------------------------------------------------------------------------

void InstallerApp::StartTransition() {
    transition_ = 0.0;
    dirty_ = true;
}

void InstallerApp::CloseWindowNow() {
    running_ = false;
}

void InstallerApp::BeginCancelAndClose() {
    cancelRequested_ = true;
    cancelFlag_.store(true);
    statusText_ = "Cancelling installation...";
    dirty_ = true;
}

void InstallerApp::RequestClose() {
    if (page_ == Page::Installing) {
        if (installing_) {
            ShowConfirmModal(
                "Cancel Installation",
                "Installation is currently in progress. Are you sure you want to cancel?",
                "Yes", "No", [this]() { BeginCancelAndClose(); });
        } else {
            CloseWindowNow();
        }
        return;
    }
    if (page_ != Page::Finish) {
        ShowConfirmModal("Cancel Installation",
                         "Are you sure you want to cancel the installation?",
                         "Yes", "No", [this]() { CloseWindowNow(); });
        return;
    }
    CloseWindowNow();
}

void InstallerApp::StartInstallation() {
    std::string candidate = pathBuffer_;
    while (candidate.size() > 1 &&
           (candidate.back() == ' ' || candidate.back() == '/')) {
        candidate.pop_back();
    }
    installPath_ = candidate;

    std::string canonical;
    std::string error;
    if (!installer::ValidateInstallRootDirectory(installPath_, canonical, error)) {
        ShowMessageModal(ModalType::Error, "Invalid Installation Path", error, "OK", nullptr);
        dirty_ = true;
        return;
    }
    installPath_ = canonical;
    pathBuffer_ = canonical;
    pathCaret_ = pathAnchor_ = pathBuffer_.size();
    pathFocus_ = false;

    page_ = Page::Installing;
    progress_ = 0.0;
    installing_ = true;
    cancelRequested_ = false;
    statusText_ = "Preparing installation...";
    StartTransition();
    LaunchWorker();
}

void InstallerApp::GoNext() {
    if (page_ == Page::Options) {
        StartInstallation();
        return;
    }
    if (page_ == Page::Finish) {
        CloseWindowNow();
        return;
    }
    if (page_ == Page::Welcome || page_ == Page::License) {
        page_ = static_cast<Page>(static_cast<int>(page_) + 1);
        if (page_ == Page::License) {
            licenseScroll_ = 0.0;
            ClampLicenseScroll();
        }
        if (page_ == Page::Options) {
            pathFocus_ = false;
            pathBuffer_ = installPath_;
            pathCaret_ = pathAnchor_ = pathBuffer_.size();
            pathScroll_ = 0.0;
        }
        StartTransition();
    }
    dirty_ = true;
}

void InstallerApp::GoPrev() {
    if (page_ == Page::Welcome || page_ == Page::Installing ||
        page_ == Page::Finish) {
        return;
    }
    page_ = static_cast<Page>(static_cast<int>(page_) - 1);
    pathFocus_ = false;
    if (page_ == Page::License) {
        licenseScroll_ = 0.0;
        ClampLicenseScroll();
    }
    StartTransition();
    dirty_ = true;
}

// ==== IMPLEMENTATION ====
namespace {

struct ComputedModalLayout {
    Rect panel;
    Rect confirm;
    Rect cancel;
    std::vector<std::string> lines;
    double messageTop = 0.0;
    double lineHeight = 0.0;
};

ComputedModalLayout ComputeModalLayout(const ModalState& modal,
                                       const TextRenderer& text) {
    ComputedModalLayout out;
    const double panelW = 640.0;
    const double wrapW = panelW - 56.0;
    out.lines = text.wrap_lines(FontWeight::Regular, 17.0, modal.message, wrapW);
    out.lineHeight = text.line_height(FontWeight::Regular, 17.0);
    const double messageH =
        static_cast<double>(std::max<size_t>(1, out.lines.size())) * out.lineHeight;
    const double panelH = 68.0 + messageH + 24.0 + 44.0 + 24.0;
    const double l = (kWindowW - panelW) / 2.0;
    const double t = (kWindowH - panelH) / 2.0;
    out.panel = {l, t, l + panelW, t + panelH};
    out.messageTop = out.panel.t + 68.0;
    out.confirm = {out.panel.r - 28.0 - 124.0, out.panel.b - 24.0 - 44.0,
                   out.panel.r - 28.0, out.panel.b - 24.0};
    out.cancel = {out.confirm.l - 12.0 - 124.0, out.confirm.t,
                  out.confirm.l - 12.0, out.confirm.b};
    return out;
}

std::string TrimTrailingSlashSimple(std::string value) {
    while (value.size() > 1 && value.back() == '/') value.pop_back();
    return value;
}

constexpr double kFolderRowHeight = 34.0;
constexpr double kFolderListPad = 3.0;
constexpr double kPathTextLeft = kWindowW - 40.0 - 154.0 - 1016.0 + 1.0 + 16.0;  // 357
constexpr double kPathTextRight = kWindowW - 40.0 - 154.0 - 1.0 - 16.0;         // 1339
constexpr double kPathEditTop = (kTitlebarH + 32.0) + 120.0 + 42.0;              // 246
constexpr double kPathEditBottom = kPathEditTop + 52.0;                          // 298
constexpr double kEditFontPx = 20.0;

bool IsPathWhitespace(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

}  // namespace

// ---------------------------------------------------------------------------
// Modals and folder browser
// ---------------------------------------------------------------------------

void InstallerApp::ShowMessageModal(ModalType type, const std::string& title,
                                    const std::string& message,
                                    const std::string& confirmLabel,
                                    std::function<void()> on_confirm) {
    modal_ = ModalState{};
    modal_.type = type;
    modal_.title = title;
    modal_.message = message;
    modal_.confirmLabel = confirmLabel.empty() ? "OK" : confirmLabel;
    modal_.onConfirm = std::move(on_confirm);
    modalHoverConfirm_ = false;
    modalHoverCancel_ = false;
    folderHoverRow_ = -1;
    hoveredButton_ = ButtonId::None;
    pressedButton_ = ButtonId::None;
    dirty_ = true;
}

void InstallerApp::ShowConfirmModal(const std::string& title,
                                    const std::string& message,
                                    const std::string& confirmLabel,
                                    const std::string& cancelLabel,
                                    std::function<void()> on_confirm) {
    ShowMessageModal(ModalType::Confirm, title, message, confirmLabel,
                     std::move(on_confirm));
    modal_.cancelLabel = cancelLabel.empty() ? "No" : cancelLabel;
    modal_.showCancel = true;
}

void InstallerApp::CloseModal() {
    modal_ = ModalState{};
    modalHoverConfirm_ = false;
    modalHoverCancel_ = false;
    folderHoverRow_ = -1;
    dirty_ = true;
}

bool InstallerApp::GetFolderLayout(Rect& panel, Rect& list, Rect& confirm,
                                   Rect& cancel) const {
    panel = {365.0, 145.0, 1185.0, 705.0};
    list = {panel.l + 28.0, panel.t + 152.0, panel.r - 28.0, panel.b - 88.0};
    confirm = {panel.r - 28.0 - 124.0, panel.b - 24.0 - 44.0,
               panel.r - 28.0, panel.b - 24.0};
    cancel = {confirm.l - 12.0 - 124.0, confirm.t, confirm.l - 12.0, confirm.b};
    return panel.width() > 0.0;
}

int InstallerApp::FolderVisibleRows(const Rect& list) const {
    const double usable = std::max(0.0, list.height() - 2.0 * kFolderListPad);
    return std::max(1, static_cast<int>(std::floor(usable / kFolderRowHeight)));
}

void InstallerApp::RefreshFolderEntries() {
    folderEntries_.clear();
    folderMessage_.clear();
    if (folderCwd_ != "/") {
        folderEntries_.push_back(FolderEntry{"..", true});
    }
    DIR* dir = ::opendir(folderCwd_.c_str());
    if (!dir) {
        folderMessage_ = std::string("Cannot read this folder: ") + std::strerror(errno);
    } else {
        struct dirent* entry = nullptr;
        errno = 0;
        while ((entry = ::readdir(dir)) != nullptr) {
            const std::string name(entry->d_name);
            if (name == "." || name == "..") continue;
            const std::string child =
                folderCwd_ == "/" ? "/" + name : folderCwd_ + "/" + name;
            if (IsExistingDirectory(child)) {
                folderEntries_.push_back(FolderEntry{name, false});
            }
        }
        if (errno != 0 && folderEntries_.size() <= 1) {
            folderMessage_ = std::string("Cannot read this folder: ") + std::strerror(errno);
        }
        ::closedir(dir);
    }
    std::sort(folderEntries_.begin() + (folderCwd_ != "/" ? 1 : 0),
              folderEntries_.end(), [](const FolderEntry& a, const FolderEntry& b) {
                  const std::string la = ToLowerAscii(a.name);
                  const std::string lb = ToLowerAscii(b.name);
                  if (la != lb) return la < lb;
                  return a.name < b.name;
              });
    Rect panel, list, confirm, cancel;
    GetFolderLayout(panel, list, confirm, cancel);
    const int visible = FolderVisibleRows(list);
    const int hiddenRows = std::max(0, static_cast<int>(folderEntries_.size()) - visible);
    const double maxScroll = static_cast<double>(hiddenRows) * kFolderRowHeight;
    folderScroll_ = std::max(0.0, std::min(folderScroll_, maxScroll));
    folderHoverRow_ = -1;
}

void InstallerApp::OpenFolderBrowser() {
    std::string start = TrimTrailingSlashSimple(installPath_);
    while (start.size() > 1 && !IsExistingDirectory(start)) {
        const std::string parent = ParentDir(start);
        if (parent.empty() || parent == start) {
            start.clear();
            break;
        }
        start = parent;
    }
    if (start.empty() || !IsExistingDirectory(start)) {
        const std::string home = GetHomeDirectory();
        start = (!home.empty() && IsExistingDirectory(home)) ? home : "/";
    }
    folderCwd_ = TrimTrailingSlashSimple(start);
    if (folderCwd_.empty()) folderCwd_ = "/";
    modal_ = ModalState{};
    modal_.type = ModalType::Folder;
    modal_.title = "Select installation directory";
    modal_.confirmLabel = "Select";
    modal_.cancelLabel = "Cancel";
    modal_.showCancel = true;
    modalHoverConfirm_ = false;
    modalHoverCancel_ = false;
    folderScroll_ = 0.0;
    hoveredButton_ = ButtonId::None;
    pressedButton_ = ButtonId::None;
    RefreshFolderEntries();
    dirty_ = true;
}

void InstallerApp::NavigateFolder(const std::string& path) {
    if (!IsExistingDirectory(path)) return;
    folderCwd_ = TrimTrailingSlashSimple(path);
    if (folderCwd_.empty()) folderCwd_ = "/";
    folderScroll_ = 0.0;
    RefreshFolderEntries();
    dirty_ = true;
}

void InstallerApp::HandleModalClick(double x, double y) {
    if (modal_.type == ModalType::None) return;
    if (modal_.type == ModalType::Folder) {
        Rect panel, list, confirm, cancel;
        GetFolderLayout(panel, list, confirm, cancel);
        if (confirm.contains(x, y)) {
            const std::string target =
                folderCwd_ == "/" ? "/Nirqoba" : folderCwd_ + "/Nirqoba";
            SetInstallPath(target);
            pathFocus_ = false;
            CloseModal();
            return;
        }
        if (cancel.contains(x, y)) {
            CloseModal();
            return;
        }
        if (list.contains(x, y)) {
            const double local = y - (list.t + kFolderListPad) + folderScroll_;
            if (local >= 0.0) {
                const int row = static_cast<int>(std::floor(local / kFolderRowHeight));
                if (row >= 0 && row < static_cast<int>(folderEntries_.size())) {
                    const FolderEntry entry = folderEntries_[static_cast<size_t>(row)];
                    if (entry.isParent) {
                        NavigateFolder(ParentDir(folderCwd_));
                    } else {
                        NavigateFolder(folderCwd_ == "/" ? "/" + entry.name
                                                         : folderCwd_ + "/" + entry.name);
                    }
                }
            }
        }
        return;
    }

    const ComputedModalLayout layout = ComputeModalLayout(modal_, *text_);
    if (layout.confirm.contains(x, y)) {
        auto callback = modal_.onConfirm;
        CloseModal();
        if (callback) callback();
        return;
    }
    if (modal_.showCancel && layout.cancel.contains(x, y)) {
        CloseModal();
    }
}

void InstallerApp::HandleModalMotion(double x, double y) {
    if (modal_.type == ModalType::None) return;
    if (modal_.type == ModalType::Folder) {
        Rect panel, list, confirm, cancel;
        GetFolderLayout(panel, list, confirm, cancel);
        const bool newHoverConfirm = confirm.contains(x, y);
        const bool newHoverCancel = cancel.contains(x, y);
        int newRow = -1;
        if (list.contains(x, y)) {
            const double local = y - (list.t + kFolderListPad) + folderScroll_;
            if (local >= 0.0) {
                const int row = static_cast<int>(std::floor(local / kFolderRowHeight));
                if (row >= 0 && row < static_cast<int>(folderEntries_.size())) {
                    newRow = row;
                }
            }
        }
        if (newHoverConfirm != modalHoverConfirm_ ||
            newHoverCancel != modalHoverCancel_ || newRow != folderHoverRow_) {
            modalHoverConfirm_ = newHoverConfirm;
            modalHoverCancel_ = newHoverCancel;
            folderHoverRow_ = newRow;
            dirty_ = true;
        }
        return;
    }
    const ComputedModalLayout layout = ComputeModalLayout(modal_, *text_);
    const bool newHoverConfirm = layout.confirm.contains(x, y);
    const bool newHoverCancel = modal_.showCancel && layout.cancel.contains(x, y);
    if (newHoverConfirm != modalHoverConfirm_ || newHoverCancel != modalHoverCancel_) {
        modalHoverConfirm_ = newHoverConfirm;
        modalHoverCancel_ = newHoverCancel;
        dirty_ = true;
    }
}

// ---------------------------------------------------------------------------
// Installation path editing
// ---------------------------------------------------------------------------

void InstallerApp::SetInstallPath(const std::string& path) {
    installPath_ = path;
    pathBuffer_ = path;
    pathCaret_ = pathAnchor_ = pathBuffer_.size();
    pathScroll_ = 0.0;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
    dirty_ = true;
}

void InstallerApp::ToggleAddToPath() {
    addToPath_ = !addToPath_;
    dirty_ = true;
}

void InstallerApp::TogglePerUser() {
    const std::string current = TrimTrailingSlashSimple(pathBuffer_);
    const std::string defaultAll = TrimTrailingSlashSimple(defaultAllPath_);
    const std::string defaultUser = TrimTrailingSlashSimple(defaultUserPath_);
    perUserInstall_ = !perUserInstall_;
    if (perUserInstall_) {
        if (current == defaultAll || current.empty()) SetInstallPath(defaultUserPath_);
    } else {
        if (current == defaultUser || current.empty()) SetInstallPath(defaultAllPath_);
    }
    dirty_ = true;
}

void InstallerApp::ClearPathSelection() {
    pathAnchor_ = pathCaret_;
}

void InstallerApp::DeletePathSelection() {
    const size_t start = PathSelectionStart();
    const size_t end = PathSelectionEnd();
    if (start == end) return;
    pathBuffer_.erase(start, end - start);
    pathCaret_ = pathAnchor_ = start;
    installPath_ = pathBuffer_;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
}

void InstallerApp::InsertPathText(const std::string& text) {
    std::string clean;
    clean.reserve(text.size());
    for (char ch : text) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20 || c == 0x7F) continue;
        clean.push_back(ch);
    }
    if (clean.empty()) return;
    DeletePathSelection();
    if (pathCaret_ > pathBuffer_.size()) pathCaret_ = pathBuffer_.size();
    pathBuffer_.insert(pathCaret_, clean);
    pathCaret_ = pathAnchor_ = pathCaret_ + clean.size();
    installPath_ = pathBuffer_;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
    dirty_ = true;
}

void InstallerApp::BackspacePath() {
    if (PathSelectionStart() != PathSelectionEnd()) {
        DeletePathSelection();
        dirty_ = true;
        return;
    }
    if (pathCaret_ == 0) return;
    const size_t prev = PrevUtf8Position(pathBuffer_, pathCaret_);
    pathBuffer_.erase(prev, pathCaret_ - prev);
    pathCaret_ = pathAnchor_ = prev;
    installPath_ = pathBuffer_;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
    dirty_ = true;
}

void InstallerApp::DeletePathForward() {
    if (PathSelectionStart() != PathSelectionEnd()) {
        DeletePathSelection();
        dirty_ = true;
        return;
    }
    if (pathCaret_ >= pathBuffer_.size()) return;
    const size_t next = NextUtf8Position(pathBuffer_, pathCaret_);
    pathBuffer_.erase(pathCaret_, next - pathCaret_);
    installPath_ = pathBuffer_;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
    dirty_ = true;
}

void InstallerApp::MovePathCaret(size_t new_pos, bool extend_selection) {
    if (new_pos > pathBuffer_.size()) new_pos = pathBuffer_.size();
    pathCaret_ = new_pos;
    if (!extend_selection) pathAnchor_ = new_pos;
    lastCaretActivity_ = Clock::now();
    EnsurePathCaretVisible();
    dirty_ = true;
}

void InstallerApp::MovePathWord(bool left, bool extend_selection) {
    if (!extend_selection && PathSelectionStart() != PathSelectionEnd()) {
        MovePathCaret(left ? PathSelectionStart() : PathSelectionEnd(), false);
        return;
    }
    size_t pos = pathCaret_;
    if (left) {
        while (pos > 0) {
            const size_t prev = PrevUtf8Position(pathBuffer_, pos);
            if (!IsPathWhitespace(pathBuffer_[prev])) break;
            pos = prev;
        }
        while (pos > 0) {
            const size_t prev = PrevUtf8Position(pathBuffer_, pos);
            if (IsPathWhitespace(pathBuffer_[prev])) break;
            pos = prev;
        }
    } else {
        while (pos < pathBuffer_.size() && IsPathWhitespace(pathBuffer_[pos])) {
            pos = NextUtf8Position(pathBuffer_, pos);
        }
        while (pos < pathBuffer_.size() && !IsPathWhitespace(pathBuffer_[pos])) {
            pos = NextUtf8Position(pathBuffer_, pos);
        }
    }
    MovePathCaret(pos, extend_selection);
}

void InstallerApp::CopyPathSelection(bool cut) {
    const size_t start = PathSelectionStart();
    const size_t end = PathSelectionEnd();
    if (start == end) return;
    clipboard_ = pathBuffer_.substr(start, end - start);
    XSetSelectionOwner(dpy_, clipboardAtom_, win_, CurrentTime);
    XFlush(dpy_);
    if (cut) {
        DeletePathSelection();
        dirty_ = true;
    }
}

void InstallerApp::RequestClipboardPaste() {
    if (!dpy_ || !win_) return;
    if (XGetSelectionOwner(dpy_, clipboardAtom_) == win_) {
        InsertPathText(clipboard_);
        return;
    }
    XConvertSelection(dpy_, clipboardAtom_, utf8Atom_, propertyAtom_, win_, CurrentTime);
    XFlush(dpy_);
}

double InstallerApp::PathCaretX(size_t byte_pos) const {
    if (!text_) return 0.0;
    if (byte_pos > pathBuffer_.size()) byte_pos = pathBuffer_.size();
    return text_->measure_line(FontWeight::Regular, kEditFontPx,
                               pathBuffer_.substr(0, byte_pos));
}

void InstallerApp::EnsurePathCaretVisible() {
    if (!text_) return;
    const double avail = kPathTextRight - kPathTextLeft;
    const double total = PathCaretX(pathBuffer_.size());
    const double maxScroll = std::max(0.0, total - avail);
    const double caretX = PathCaretX(pathCaret_);
    if (total <= avail) {
        pathScroll_ = 0.0;
        return;
    }
    if (caretX - pathScroll_ > avail) pathScroll_ = caretX - avail;
    if (caretX < pathScroll_) pathScroll_ = caretX;
    pathScroll_ = std::max(0.0, std::min(pathScroll_, maxScroll));
}

size_t InstallerApp::HitTestPath(double x) const {
    if (!text_) return 0;
    const double target = x - kPathTextLeft + pathScroll_;
    if (target <= 0.0) return 0;
    size_t pos = 0;
    double prevW = 0.0;
    while (pos < pathBuffer_.size()) {
        const size_t next = NextUtf8Position(pathBuffer_, pos);
        const double w = text_->measure_line(FontWeight::Regular, kEditFontPx,
                                             pathBuffer_.substr(0, next));
        if (w >= target) {
            return (target - prevW <= w - target) ? pos : next;
        }
        prevW = w;
        pos = next;
    }
    return pathBuffer_.size();
}

// ==== IMPLEMENTATION ====
namespace {

constexpr double kPi = 3.14159265358979323846;

TextStyle MakeStyle(FontWeight weight, double size, uint32_t rgb,
                    HAlign align = HAlign::Left, VAlign valign = VAlign::Top,
                    double alpha = 1.0) {
    TextStyle style;
    style.weight = weight;
    style.size = size;
    style.rgb = rgb;
    style.alpha = alpha;
    style.align = align;
    style.valign = valign;
    return style;
}

void FillCircle(cairo_t* cr, double cx, double cy, double r, uint32_t rgb,
                double alpha = 1.0) {
    cairo_new_path(cr);
    cairo_arc(cr, cx, cy, r, 0.0, 2.0 * kPi);
    SetColor(cr, rgb, alpha);
    cairo_fill(cr);
}

void StrokeCircle(cairo_t* cr, double cx, double cy, double r, uint32_t rgb,
                  double alpha = 1.0, double line_width = 1.0) {
    cairo_new_path(cr);
    cairo_arc(cr, cx, cy, r, 0.0, 2.0 * kPi);
    SetColor(cr, rgb, alpha);
    cairo_set_line_width(cr, line_width);
    cairo_stroke(cr);
}

void DrawLine(cairo_t* cr, double x0, double y0, double x1, double y1,
              uint32_t rgb, double alpha = 1.0, double line_width = 1.0) {
    cairo_new_path(cr);
    cairo_move_to(cr, x0, y0);
    cairo_line_to(cr, x1, y1);
    SetColor(cr, rgb, alpha);
    cairo_set_line_width(cr, line_width);
    cairo_stroke(cr);
}

}  // namespace

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

void InstallerApp::Render() {
    if (!cr_) return;
    cairo_save(cr_);
    cairo_set_operator(cr_, CAIRO_OPERATOR_SOURCE);
    SetColor(cr_, Color::Background);
    cairo_paint(cr_);
    cairo_set_operator(cr_, CAIRO_OPERATOR_OVER);

    DrawSidebar();
    DrawTitleBar();

    // Slide each new page into place with a short ease-out transition.
    const double t = std::max(0.0, std::min(1.0, transition_));
    const double eased = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
    cairo_save(cr_);
    cairo_translate(cr_, (1.0 - eased) * 44.0, 0.0);
    switch (page_) {
        case Page::Welcome: DrawPageWelcome(); break;
        case Page::License: DrawPageLicense(); break;
        case Page::Options: DrawPageOptions(); break;
        case Page::Installing: DrawPageInstalling(); break;
        case Page::Finish: DrawPageFinish(); break;
        case Page::Count: break;
    }
    cairo_restore(cr_);

    DrawButtonBar();
    DrawButtons();

    // Native-control counterparts are hidden while the page slides in.
    if (transition_ >= 1.0) {
        if (page_ == Page::License) DrawLicenseText();
        if (page_ == Page::Options) {
            DrawPathEditor();
            DrawBrowseButton();
        }
    }

    DrawModal();
    cairo_restore(cr_);

    if (xlibCr_ && xlibSurface_ && backBuffer_) {
        cairo_surface_flush(backBuffer_);
        cairo_save(xlibCr_);
        cairo_set_operator(xlibCr_, CAIRO_OPERATOR_SOURCE);
        cairo_set_source_surface(xlibCr_, backBuffer_, 0.0, 0.0);
        cairo_paint(xlibCr_);
        cairo_restore(xlibCr_);
        cairo_surface_flush(xlibSurface_);
        XFlush(dpy_);
    }
}

void InstallerApp::DrawLogo(double cx, double cy, double scale) {
    if (!logoSurface_ || !cr_) return;
    const double box = 292.0 * scale;
    // Draw the transparent official mark directly on the dark surface, without
    // any backing tile.
    const int mark_px = std::max(1, static_cast<int>(std::lround(box)));
    cairo_surface_t* mark = GetLogoCached(mark_px);
    if (!mark) return;
    const int mark_w = cairo_image_surface_get_width(mark);
    const int mark_h = cairo_image_surface_get_height(mark);
    const double dst_x = std::lround(cx - mark_w / 2.0);
    const double dst_y = std::lround(cy - mark_h / 2.0);
    cairo_save(cr_);
    cairo_set_source_surface(cr_, mark, dst_x, dst_y);
    cairo_paint(cr_);
    cairo_restore(cr_);
}

void InstallerApp::DrawSidebar() {
    cairo_pattern_t* grad = MakeVerticalGradient(
        0.0, static_cast<double>(kWindowH),
        {{0.0, Color::Navy}, {0.5, Color::Abyss}, {1.0, Color::Panel}});
    cairo_rectangle(cr_, 0, 0, kSidebarW, kWindowH);
    cairo_set_source(cr_, grad);
    cairo_fill(cr_);
    cairo_pattern_destroy(grad);

    // Subtle right border.
    DrawLine(cr_, kSidebarW - 0.5, 0, kSidebarW - 0.5, kWindowH, Color::Navy, 0.9, 1.0);

    // Logo, centred in the top portion of the sidebar.
    const double logoSize = 120.0;
    const double logoCx = kSidebarW / 2.0;
    const double logoCy = 140.0;
    DrawLogo(logoCx, logoCy, logoSize / 292.0);

    const double wordmarkSize = 24.0;
    const double wordmarkTop = logoCy + logoSize * 0.65;
    const double wordmarkHeight = 28.0;
    const double wordmarkLine =
        text_->line_height(FontWeight::Light, wordmarkSize);
    const double wordmarkBaseline =
        wordmarkTop + (wordmarkHeight - wordmarkLine) / 2.0 +
        text_->ascent(FontWeight::Light, wordmarkSize);
    text_->draw_wordmark(cr_, wordmarkSize, Color::TextPrimary,
                         kSidebarW / 2.0, wordmarkBaseline);

    DrawLine(cr_, 24.0, 278.5, kSidebarW - 24.0, 278.5, Color::Separator, 1.0, 1.0);

    static const char* const kStepNames[] = {"Welcome", "License", "Options",
                                             "Installing", "Finish"};
    const double stepStartY = 310.0;
    const double stepSpacing = 56.0;
    const double paddingL = 28.0;
    const double stepR = 11.0;
    const double labelGap = 14.0;
    const int current = static_cast<int>(page_);

    for (int i = 0; i < static_cast<int>(Page::Count); ++i) {
        const double stepY = stepStartY + i * stepSpacing;
        const bool isActive = (i == current);
        const bool isDone = (i < current);
        const double cx = paddingL + stepR;
        const double cy = stepY + stepSpacing * 0.5 - 4.0;

        // Connector between steps runs along the circle column.
        if (i < static_cast<int>(Page::Count) - 1) {
            const double lineTop = cy + stepR + 3.0;
            const double nextCy = (stepStartY + (i + 1) * stepSpacing) +
                                  (stepSpacing * 0.5 - 4.0);
            const double lineBot = nextCy - stepR - 3.0;
            if (isDone) {
                DrawLine(cr_, cx, lineTop, cx, lineBot, Color::Sky, 0.7, 1.0);
            } else {
                DrawLine(cr_, cx, lineTop, cx, lineBot, Color::Navy, 0.8, 1.0);
            }
        }

        if (isActive) {
            FillCircle(cr_, cx, cy, stepR, Color::Accent);
            StrokeCircle(cr_, cx, cy, stepR, Color::Lavender, 1.0, 1.5);
        } else if (isDone) {
            FillCircle(cr_, cx, cy, stepR, Color::Navy, 0.9);
            StrokeCircle(cr_, cx, cy, stepR, Color::Success, 1.0, 1.5);
        } else {
            FillCircle(cr_, cx, cy, stepR, Color::Core, 0.9);
            StrokeCircle(cr_, cx, cy, stepR, Color::Navy, 1.0, 1.5);
        }

        if (isDone) {
            DrawLine(cr_, cx - 3.5, cy + 0.5, cx - 0.5, cy + 3.5, Color::White, 1.0, 1.5);
            DrawLine(cr_, cx - 0.5, cy + 3.5, cx + 4.5, cy - 3.0, Color::White, 1.0, 1.5);
        } else {
            const std::string number = std::to_string(i + 1);
            text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 11.0,
                                            isActive ? Color::White : Color::TextMuted,
                                            HAlign::Center, VAlign::Middle),
                             number, cx - stepR, cy - stepR, cx + stepR, cy + stepR);
        }

        const double labelL = cx + stepR + labelGap;
        const FontWeight labelWeight =
            isActive ? FontWeight::SemiBold : FontWeight::Regular;
        const uint32_t labelColor = isActive ? Color::TextPrimary
                                      : (isDone ? Color::Success : Color::TextMuted);
        text_->draw_text(cr_, MakeStyle(labelWeight, 16.0, labelColor,
                                        HAlign::Left, VAlign::Middle),
                         kStepNames[i], labelL, cy - stepR,
                         static_cast<double>(kSidebarW) - 12.0, cy + stepR);
    }

    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 12.0, Color::TextMuted,
                                    HAlign::Center, VAlign::Top),
                     "Copyright (2026-) Muhammad Tahmid Ahnaf",
                     0.0, kWindowH - 34.0, static_cast<double>(kSidebarW),
                     kWindowH - 12.0);
}

void InstallerApp::DrawTitleBar() {
    const double contentL = kSidebarW;
    const double contentR = kWindowW;

    cairo_rectangle(cr_, contentL, 0, contentR - contentL, kTitlebarH);
    SetColor(cr_, Color::Panel);
    cairo_fill(cr_);
    DrawLine(cr_, contentL, kTitlebarH - 0.5, contentR, kTitlebarH - 0.5,
             Color::Separator, 1.0, 1.0);

    static const char* const kPageTitles[] = {
        "Welcome to Nirqoba Setup", "License Agreement", "Installation Options",
        "Installing...", "Setup Complete"};
    const int pageIndex = std::min(static_cast<int>(page_),
                                   static_cast<int>(Page::Count) - 1);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 17.0, Color::TextSecondary,
                                    HAlign::Left, VAlign::Middle),
                     kPageTitles[pageIndex], contentL + 20.0, 0.0,
                     contentR - 120.0, kTitlebarH);

    // Minimize button: [contentR - 96, contentR - 48].
    const double btnW = 48.0;
    const double btnH = kTitlebarH;
    const double minL = contentR - btnW * 2.0;
    const double minR = minL + btnW;
    if (hoverMin_) {
        cairo_rectangle(cr_, minL, 0, minR - minL, btnH);
        SetColor(cr_, Color::SurfaceLight);
        cairo_fill(cr_);
    }
    const double minMidX = (minL + minR) / 2.0;
    const double minMidY = btnH / 2.0;
    DrawLine(cr_, minMidX - 7.0, minMidY, minMidX + 7.0, minMidY,
             hoverMin_ ? Color::White : Color::TextSecondary, 1.0, 2.0);

    // Close button: [contentR - 48, contentR].
    const double closeL = contentR - btnW;
    const double closeR = contentR;
    if (hoverClose_) {
        cairo_rectangle(cr_, closeL, 0, closeR - closeL, btnH);
        SetColor(cr_, Color::Violet);
        cairo_fill(cr_);
    }
    const double closeMidX = (closeL + closeR) / 2.0;
    const double closeMidY = btnH / 2.0;
    const uint32_t closeGlyph = hoverClose_ ? Color::White : Color::TextSecondary;
    DrawLine(cr_, closeMidX - 6.0, closeMidY - 6.0, closeMidX + 6.0, closeMidY + 6.0,
             closeGlyph, 1.0, 2.0);
    DrawLine(cr_, closeMidX + 6.0, closeMidY - 6.0, closeMidX - 6.0, closeMidY + 6.0,
             closeGlyph, 1.0, 2.0);
}

void InstallerApp::DrawPageWelcome() {
    const double cL = kSidebarW + 64.0;
    const double cR = kWindowW - 64.0;
    const double cT = 118.0;

    text_->draw_text(cr_, MakeStyle(FontWeight::Light, 44.0, Color::TextPrimary),
                     "Welcome to Nirqoba", cL, cT, cR, cT + 60.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 23.0, Color::Accent),
                     "Compiler setup for Linux", cL, cT + 72.0, cR, cT + 108.0);

    const double cardT = cT + 146.0;
    const double cardB = cardT + 150.0;
    FillRoundedRect(cr_, cL, cardT, cR, cardB, 12.0, Color::Surface);
    StrokeRoundedRect(cr_, cL, cardT, cR, cardB, 12.0, Color::AccentBorder,
                      1.0, 1.0);

    if (!welcomeLines_.empty()) {
        text_->draw_lines(cr_, MakeStyle(FontWeight::Regular, 22.0,
                                         Color::TextSecondary,
                                         HAlign::Left, VAlign::Middle),
                          welcomeLines_, cL + 36.0, cardT + 24.0, cR - 36.0,
                          cardB - 24.0);
    }
}

void InstallerApp::DrawPageLicense() {
    const double cL = kSidebarW + 40.0;
    const double cR = kWindowW - 40.0;
    const double cT = kTitlebarH + 32.0;

    text_->draw_text(cr_, MakeStyle(FontWeight::Light, 36.0, Color::TextPrimary),
                     "License Agreement", cL, cT, cR, cT + 52.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 18.0, Color::TextSecondary),
                     "Open source licenses", cL, cT + 58.0, cR, cT + 86.0);
    DrawLine(cr_, cL, cT + 96.5, cR, cT + 96.5, Color::Separator, 1.0, 1.0);

    const double boxT = cT + 108.0;
    const double boxB = kWindowH - 100.0;
    FillRoundedRect(cr_, cL, boxT, cR, boxB, 6.0, Color::Surface);
    StrokeRoundedRect(cr_, cL, boxT, cR, boxB, 6.0, Color::AccentBorder, 1.0, 1.0);
}

void InstallerApp::DrawOptionCard(int cardIndex, bool isChecked, bool isHovered,
                                  const std::string& title,
                                  const std::string& subtitle,
                                  const std::string& badgeText, int iconType) {
    Rect rect;
    OptionCardRect(cardIndex, rect);
    const double l = rect.l, t = rect.t, r = rect.r, b = rect.b;
    const double cy = (t + b) / 2.0;

    // 1. Card container background and border.
    if (isChecked) {
        FillRoundedRect(cr_, l, t, r, b, 10.0,
                        isHovered ? Color::SurfaceLight : Color::Surface);
        StrokeRoundedRect(cr_, l, t, r, b, 10.0,
                          isHovered ? Color::Lavender : Color::Violet, 1.0, 1.5);
    } else {
        FillRoundedRect(cr_, l, t, r, b, 10.0,
                        isHovered ? Color::Surface : Color::Panel);
        StrokeRoundedRect(cr_, l, t, r, b, 10.0,
                          isHovered ? Color::Navy : Color::Surface, 1.0, 1.0);
    }

    // 2. Icon tile on the left.
    const double iconBoxL = l + 22.0;
    const double iconBoxT = cy - 22.0;
    const double iconBoxR = iconBoxL + 44.0;
    const double iconBoxB = cy + 22.0;
    const double iconCx = (iconBoxL + iconBoxR) / 2.0;
    if (isChecked) {
        FillRoundedRect(cr_, iconBoxL, iconBoxT, iconBoxR, iconBoxB, 8.0, Color::Indigo, 0.95);
        StrokeRoundedRect(cr_, iconBoxL, iconBoxT, iconBoxR, iconBoxB, 8.0,
                          Color::Violet, 0.8, 1.0);
    } else {
        FillRoundedRect(cr_, iconBoxL, iconBoxT, iconBoxR, iconBoxB, 8.0, Color::Core, 0.9);
        StrokeRoundedRect(cr_, iconBoxL, iconBoxT, iconBoxR, iconBoxB, 8.0,
                          Color::Navy, 0.8, 1.0);
    }

    if (iconType == 0) {
        // Terminal prompt: "> _".
        const uint32_t promptColor = isChecked ? Color::Lavender : Color::Sky;
        const uint32_t cursorColor = isChecked ? Color::White : Color::TextSecondary;
        DrawLine(cr_, iconCx - 7.0, cy - 6.0, iconCx - 1.0, cy, promptColor, 1.0, 2.2);
        DrawLine(cr_, iconCx - 1.0, cy, iconCx - 7.0, cy + 6.0, promptColor, 1.0, 2.2);
        DrawLine(cr_, iconCx + 2.0, cy + 6.0, iconCx + 9.0, cy + 6.0, cursorColor, 1.0, 2.2);
    } else {
        // Per-user profile: head + shoulders.
        const uint32_t userColor = isChecked ? Color::Lavender : Color::Sky;
        FillCircle(cr_, iconCx, cy - 7.0, 6.5, userColor);
        FillRoundedRect(cr_, iconCx - 13.0, cy + 2.0, iconCx + 13.0, cy + 12.0,
                        5.0, userColor);
    }

    // 3. Typography and badge.
    const double textL = iconBoxR + 18.0;
    const double titleY = cy - 22.0;
    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 17.0,
                                    isChecked ? Color::TextPrimary : Color::TextSecondary),
                     title, textL, titleY, r - 220.0, titleY + 24.0);

    if (!badgeText.empty()) {
        const double badgeL = textL + 236.0;
        const double badgeT = titleY + 1.0;
        const double badgeR = badgeL + 112.0;
        const double badgeB = badgeT + 21.0;
        FillRoundedRect(cr_, badgeL, badgeT, badgeR, badgeB, 4.0, Color::Indigo);
        StrokeRoundedRect(cr_, badgeL, badgeT, badgeR, badgeB, 4.0, Color::Violet,
                          0.9, 1.0);
        text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 10.0, Color::Lavender,
                                        HAlign::Center, VAlign::Middle),
                         badgeText, badgeL, badgeT, badgeR, badgeB);
    }

    const double subY = cy + 4.0;
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 13.5, Color::TextMuted),
                     subtitle, textL, subY, r - 220.0, subY + 22.0);

    // 4. Toggle switch on the right.
    const double switchR = r - 32.0;
    const double switchL = switchR - 52.0;
    const double switchT = cy - 14.0;
    const double switchB = cy + 14.0;
    if (isChecked) {
        FillRoundedRect(cr_, switchL, switchT, switchR, switchB, 14.0, Color::Violet);
        StrokeRoundedRect(cr_, switchL, switchT, switchR, switchB, 14.0,
                          Color::Lavender, 1.0, 1.0);
        FillCircle(cr_, switchR - 14.0, cy, 10.0, Color::Paper);
    } else {
        FillRoundedRect(cr_, switchL, switchT, switchR, switchB, 14.0, Color::Core);
        StrokeRoundedRect(cr_, switchL, switchT, switchR, switchB, 14.0,
                          Color::Navy, 1.0, 1.0);
        FillCircle(cr_, switchL + 14.0, cy, 10.0, Color::Slate);
    }

    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 13.0,
                                    isChecked ? Color::Accent : Color::TextMuted,
                                    HAlign::Right, VAlign::Middle),
                     isChecked ? "Enabled" : "Disabled",
                     switchL - 90.0, cy - 12.0, switchL - 12.0, cy + 12.0);
}

void InstallerApp::DrawPageOptions() {
    const double cL = kSidebarW + 40.0;
    const double cR = kWindowW - 40.0;
    const double cT = kTitlebarH + 32.0;

    text_->draw_text(cr_, MakeStyle(FontWeight::Light, 36.0, Color::TextPrimary),
                     "Installation Options", cL, cT, cR, cT + 52.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 18.0, Color::TextSecondary),
                     "Choose where to install Nirqoba and configure installation options.",
                     cL, cT + 58.0, cR, cT + 86.0);
    DrawLine(cr_, cL, cT + 96.5, cR, cT + 96.5, Color::Separator, 1.0, 1.0);

    // Installation Directory section.
    const double sectionT = cT + 120.0;
    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 22.0, Color::TextPrimary),
                     "Installation Directory", cL, sectionT, cR, sectionT + 32.0);

    // Path edit box background (the editable text is drawn as an overlay).
    const double editT = sectionT + 42.0;
    const double editB = editT + 52.0;
    const double editR = cR - 154.0;
    FillRoundedRect(cr_, cL, editT, editR, editB, 5.0, Color::Surface);
    StrokeRoundedRect(cr_, cL, editT, editR, editB, 5.0, Color::AccentBorder, 1.0, 1.0);

    // Additional Options section.
    const double optT = editB + 44.0;
    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 22.0, Color::TextPrimary),
                     "Additional Options", cL, optT, cR, optT + 32.0);

    DrawOptionCard(1, addToPath_, hoverOptCard_ == 1,
                   "Add Nirqoba to system PATH",
                   "Enables running 'nirqoba' directly from your terminal or shell scripts",
                   "RECOMMENDED", 0);
    DrawOptionCard(2, perUserInstall_, hoverOptCard_ == 2,
                   "Install for current user only",
                   "Installs to ~/.local/share/nirqoba instead of system-wide /opt/nirqoba",
                   perUserInstall_ ? "PER-USER" : "", 1);
}

void InstallerApp::DrawPageInstalling() {
    const double cL = kSidebarW + 40.0;
    const double cR = kWindowW - 40.0;
    const double cT = kTitlebarH + 40.0;
    const double cMidX = (cL + cR) / 2.0;

    const double logoScale = 0.55 + 0.025 * std::sin(animT_ * 1.2);
    DrawLogo(cMidX, cT + 128.0, logoScale);

    text_->draw_text(cr_, MakeStyle(FontWeight::Light, 34.0, Color::TextPrimary,
                                    HAlign::Center),
                     "Installing Nirqoba", cL, cT + 300.0, cR, cT + 348.0);

    const int dotCount = static_cast<int>(animT_ * 1.5) % 4;
    const char* dots = dotCount == 0 ? "." : dotCount == 1 ? ".."
                     : dotCount == 2 ? "..." : "";
    const std::string status = statusText_ + dots;
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 17.0, Color::TextSecondary,
                                    HAlign::Center),
                     status, cL, cT + 354.0, cR, cT + 384.0);

    // Progress bar track.
    const double barL = cL;
    const double barR = cR;
    const double barT = cT + 408.0;
    const double barH = 14.0;
    const double barB = barT + barH;
    const double barRadius = barH / 2.0;
    FillRoundedRect(cr_, barL, barT, barR, barB, barRadius, Color::ProgressBg);

    const double fillW = (barR - barL) * std::max(0.0, std::min(1.0, progress_));
    if (fillW > barRadius * 2.0) {
        cairo_pattern_t* grad = MakeHorizontalGradient(
            barL, barR, {{0.0, Color::Cobalt}, {0.5, Color::Violet}, {1.0, Color::Sky}});
        RoundedRect(cr_, barL, barT, barL + fillW, barB, barRadius);
        cairo_set_source(cr_, grad);
        cairo_fill(cr_);
        cairo_pattern_destroy(grad);

        double shimmerPos = barL + fillW - 30.0 +
                            60.0 * std::fmod(animT_ * 0.8, 1.0);
        shimmerPos = std::min(shimmerPos, barL + fillW - 5.0);
        if (shimmerPos > barL) {
            FillRoundedRect(cr_, shimmerPos - 15.0, barT + 1.0,
                            shimmerPos + 15.0, barB - 1.0, 3.0, Color::White, 0.2);
        }
    }

    char pctText[32];
    std::snprintf(pctText, sizeof(pctText), "%.0f%%",
                  std::max(0.0, std::min(1.0, progress_)) * 100.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 16.0, Color::TextSecondary,
                                    HAlign::Center),
                     pctText, cL, barB + 12.0, cR, barB + 38.0);
}

void InstallerApp::DrawPageFinish() {
    const double cL = kSidebarW + 40.0;
    const double cR = kWindowW - 40.0;
    const double cT = kTitlebarH + 40.0;
    const double cMidX = (cL + cR) / 2.0;

    const double checkCx = cMidX;
    const double checkCy = cT + 70.0;
    const double checkR = 52.0;
    FillCircle(cr_, checkCx, checkCy, checkR, Color::Navy, 0.85);
    StrokeCircle(cr_, checkCx, checkCy, checkR, Color::Success, 1.0, 2.0);

    // Checkmark.
    cairo_new_path(cr_);
    cairo_move_to(cr_, checkCx - 16.0, checkCy);
    cairo_line_to(cr_, checkCx - 4.0, checkCy + 14.0);
    cairo_line_to(cr_, checkCx + 18.0, checkCy - 14.0);
    SetColor(cr_, Color::Success);
    cairo_set_line_width(cr_, 3.5);
    cairo_stroke(cr_);

    text_->draw_text(cr_, MakeStyle(FontWeight::Light, 40.0, Color::TextPrimary,
                                    HAlign::Center),
                     "Installation Complete!", cL, checkCy + checkR + 12.0,
                     cR, checkCy + checkR + 64.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 22.0, Color::TextSecondary,
                                    HAlign::Center),
                     "Nirqoba is ready to use.", cL + 20.0,
                     checkCy + checkR + 68.0, cR - 20.0, checkCy + checkR + 104.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 22.0, Color::TextMuted,
                                    HAlign::Center),
                     "Run  nirqoba --help  to get started.", cL,
                     checkCy + checkR + 116.0, cR, checkCy + checkR + 152.0);
}

// ==== IMPLEMENTATION ====

void InstallerApp::DrawButtonBar() {
    const double barT = kWindowH - 84.0;
    cairo_rectangle(cr_, kSidebarW, barT, kWindowW - kSidebarW, kWindowH - barT);
    SetColor(cr_, Color::Panel);
    cairo_fill(cr_);
    DrawLine(cr_, kSidebarW, barT + 0.5, kWindowW, barT + 0.5, Color::Separator, 1.0, 1.0);
}

void InstallerApp::DrawButton(const Rect& rect, const std::string& label,
                              bool primary, bool disabled, bool hovered,
                              bool pressed, double radius, double font_size) {
    uint32_t fill = Color::Surface;
    uint32_t border = Color::Navy;
    uint32_t textColor = Color::Paper;
    if (disabled) {
        fill = Color::Core;
        border = Color::Navy;
        textColor = Color::Slate;
    } else if (primary) {
        fill = pressed ? Color::VioletDeep : (hovered ? Color::Iris : Color::Violet);
        border = Color::Lavender;
    } else {
        fill = pressed ? Color::Navy : (hovered ? Color::SurfaceLight : Color::Surface);
        border = Color::Navy;
    }
    FillRoundedRect(cr_, rect.l, rect.t, rect.r, rect.b, radius, fill);
    StrokeRoundedRect(cr_, rect.l, rect.t, rect.r, rect.b, radius, border, 1.0, 1.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, font_size, textColor,
                                    HAlign::Center, VAlign::Middle),
                     label, rect.l, rect.t, rect.r, rect.b);
}

void InstallerApp::DrawButtons() {
    DrawButton(CancelButtonRect(), CancelButtonLabel(), false, false,
               hoveredButton_ == ButtonId::Cancel, pressedButton_ == ButtonId::Cancel);
    DrawButton(BackButtonRect(), "Back", false, !IsButtonEnabled(ButtonId::Back),
               hoveredButton_ == ButtonId::Back && IsButtonEnabled(ButtonId::Back),
               pressedButton_ == ButtonId::Back && IsButtonEnabled(ButtonId::Back));
    const bool nextEnabled = IsButtonEnabled(ButtonId::Next);
    DrawButton(NextButtonRect(), NextButtonLabel(), true, !nextEnabled,
               hoveredButton_ == ButtonId::Next && nextEnabled,
               pressedButton_ == ButtonId::Next && nextEnabled);
}

void InstallerApp::DrawBrowseButton() {
    if (page_ != Page::Options) return;
    const bool enabled = IsButtonEnabled(ButtonId::Browse);
    DrawButton(BrowseButtonRect(), "Browse", false, !enabled,
               hoveredButton_ == ButtonId::Browse && enabled,
               pressedButton_ == ButtonId::Browse && enabled);
}

LicenseMetrics InstallerApp::GetLicenseMetrics() const {
    LicenseMetrics m;
    const double ctlR = 1510.0 - 14.0;
    m.trackL = ctlR - 15.0;
    m.trackR = ctlR - 2.0;
    m.trackT = 204.0 + 2.0;
    m.trackB = 738.0 - 2.0;
    m.hasThumb = false;
    if (licenseScrollMax_ <= 0.0) return m;
    const double trackH = m.trackB - m.trackT;
    const double viewH = 738.0 - 204.0;
    const double totalH = viewH + licenseScrollMax_;
    const double thumbH = std::max(24.0, trackH * (viewH / totalH));
    const double frac = std::max(0.0, std::min(1.0, licenseScroll_ / licenseScrollMax_));
    m.thumbT = m.trackT + (trackH - thumbH) * frac;
    m.thumbB = m.thumbT + thumbH;
    m.hasThumb = true;
    return m;
}

void InstallerApp::DrawLicenseText() {
    const double textL = 370.0;
    const double textR = 1463.0;
    const double viewTop = 204.0;
    const double viewBottom = 738.0;
    text_->draw_lines(cr_, MakeStyle(FontWeight::Regular, 16.0, Color::TextPrimary),
                      licenseLines_, textL, viewTop, textR, viewBottom,
                      licenseScroll_, true);

    const LicenseMetrics m = GetLicenseMetrics();
    if (!m.hasThumb) return;
    FillRoundedRect(cr_, m.trackL, m.trackT, m.trackR, m.trackB,
                    (m.trackR - m.trackL) / 2.0, Color::ProgressBg, 0.9);
    FillRoundedRect(cr_, m.trackL + 2.0, m.thumbT, m.trackR - 2.0, m.thumbB,
                    std::max(1.0, (m.trackR - m.trackL - 4.0) / 2.0),
                    Color::TextSecondary, licenseThumbDrag_ ? 0.9 : 0.65);
}

void InstallerApp::DrawPathEditor() {
    if (!text_ || page_ != Page::Options) return;

    cairo_save(cr_);
    cairo_rectangle(cr_, kPathTextLeft, kPathEditTop + 2.0,
                    kPathTextRight - kPathTextLeft, 48.0);
    cairo_clip(cr_);

    if (pathFocus_) {
        const size_t selStart = PathSelectionStart();
        const size_t selEnd = PathSelectionEnd();
        if (selStart != selEnd) {
            const double x1 = kPathTextLeft + PathCaretX(selStart) - pathScroll_;
            const double x2 = kPathTextLeft + PathCaretX(selEnd) - pathScroll_;
            cairo_rectangle(cr_, x1, kPathEditTop + 9.0, std::max(1.0, x2 - x1), 34.0);
            SetColor(cr_, Color::AccentBorder, 0.7);
            cairo_fill(cr_);
        }
    }

    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, kEditFontPx, Color::TextPrimary,
                                    HAlign::Left, VAlign::Middle),
                     pathBuffer_, kPathTextLeft - pathScroll_, kPathEditTop,
                     kPathTextLeft - pathScroll_ + 20000.0, kPathEditBottom);

    if (pathFocus_ && caretBlinkVisible_) {
        const double caretX = kPathTextLeft + PathCaretX(pathCaret_) - pathScroll_;
        DrawLine(cr_, caretX, kPathEditTop + 13.0, caretX, kPathEditBottom - 13.0,
                 Color::TextPrimary, 1.0, 1.5);
    }
    cairo_restore(cr_);
}

void InstallerApp::DrawModal() {
    if (modal_.type == ModalType::None) return;

    cairo_rectangle(cr_, 0, 0, kWindowW, kWindowH);
    SetColor(cr_, Color::AbyssBg, 0.68);
    cairo_fill(cr_);

    if (modal_.type == ModalType::Folder) {
        DrawFolderModal();
        return;
    }

    const ComputedModalLayout layout = ComputeModalLayout(modal_, *text_);
    const Rect& p = layout.panel;
    FillRoundedRect(cr_, p.l - 1.0, p.t + 2.0, p.r + 1.0, p.b + 4.0, 14.0, Color::AbyssBg, 0.45);
    FillRoundedRect(cr_, p.l, p.t, p.r, p.b, 12.0, Color::Surface);
    StrokeRoundedRect(cr_, p.l, p.t, p.r, p.b, 12.0, Color::AccentBorder, 0.95, 1.0);

    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 24.0, Color::TextPrimary,
                                    HAlign::Left, VAlign::Middle),
                     modal_.title, p.l + 28.0, p.t + 22.0, p.r - 28.0, p.t + 60.0);
    text_->draw_lines(cr_, MakeStyle(FontWeight::Regular, 17.0, Color::TextPrimary,
                                     HAlign::Left, VAlign::Top, 0.92),
                      layout.lines, p.l + 28.0, layout.messageTop, p.r - 28.0,
                      layout.confirm.t - 16.0, 0.0, false);

    if (modal_.showCancel) {
        DrawButton(layout.cancel, modal_.cancelLabel, false, false,
                   modalHoverCancel_, false, 6.0, 16.0);
    }
    DrawButton(layout.confirm, modal_.confirmLabel, true, false,
               modalHoverConfirm_, false, 6.0, 16.0);
}

void InstallerApp::DrawFolderModal() {
    Rect panel, list, confirm, cancel;
    GetFolderLayout(panel, list, confirm, cancel);

    FillRoundedRect(cr_, panel.l - 1.0, panel.t + 2.0, panel.r + 1.0, panel.b + 4.0,
                    14.0, Color::AbyssBg, 0.45);
    FillRoundedRect(cr_, panel.l, panel.t, panel.r, panel.b, 12.0, Color::Panel);
    StrokeRoundedRect(cr_, panel.l, panel.t, panel.r, panel.b, 12.0,
                      Color::AccentBorder, 0.95, 1.0);

    text_->draw_text(cr_, MakeStyle(FontWeight::SemiBold, 24.0, Color::TextPrimary,
                                    HAlign::Left, VAlign::Middle),
                     "Select installation directory", panel.l + 28.0, panel.t + 20.0,
                     panel.r - 28.0, panel.t + 56.0);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 15.0, Color::TextSecondary),
                     "Browse to a folder. Nirqoba will be installed into a 'Nirqoba' subfolder inside it.",
                     panel.l + 28.0, panel.t + 58.0, panel.r - 28.0, panel.t + 84.0);

    // Current folder path display.
    const Rect pathField{panel.l + 28.0, panel.t + 96.0, panel.r - 28.0, panel.t + 138.0};
    FillRoundedRect(cr_, pathField.l, pathField.t, pathField.r, pathField.b, 6.0,
                    Color::Surface);
    StrokeRoundedRect(cr_, pathField.l, pathField.t, pathField.r, pathField.b, 6.0,
                      Color::AccentBorder, 1.0, 1.0);
    const double pathW = text_->measure_line(FontWeight::Regular, 16.0, folderCwd_);
    const double pathAvail = pathField.width() - 28.0;
    const double pathOffset = std::max(0.0, pathW - pathAvail);
    cairo_save(cr_);
    cairo_rectangle(cr_, pathField.l + 12.0, pathField.t + 2.0,
                    pathField.width() - 24.0, pathField.height() - 4.0);
    cairo_clip(cr_);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 16.0, Color::TextPrimary,
                                    HAlign::Left, VAlign::Middle),
                     folderCwd_, pathField.l + 14.0 - pathOffset, pathField.t,
                     pathField.l + 14.0 - pathOffset + 12000.0, pathField.b);
    cairo_restore(cr_);

    // Folder list.
    FillRoundedRect(cr_, list.l, list.t, list.r, list.b, 6.0, Color::Background);
    StrokeRoundedRect(cr_, list.l, list.t, list.r, list.b, 6.0, Color::Separator,
                      1.0, 1.0);

    const int visibleRows = FolderVisibleRows(list);
    const int entryCount = static_cast<int>(folderEntries_.size());
    const bool needScroll = entryCount > visibleRows;
    const double rightPad = needScroll ? 22.0 : 8.0;

    cairo_save(cr_);
    RoundedRect(cr_, list.l + 1.0, list.t + 1.0, list.r - 1.0, list.b - 1.0, 5.0);
    cairo_clip(cr_);

    if (entryCount == 0) {
        const std::string emptyMessage = folderMessage_.empty()
                                             ? "This folder has no subfolders."
                                             : folderMessage_;
        text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 16.0, Color::TextSecondary),
                         emptyMessage, list.l + 20.0, list.t + 16.0, list.r - 20.0,
                         list.b - 16.0, true);
    }

    for (int i = 0; i < entryCount; ++i) {
        const double rowTop = list.t + kFolderListPad +
                              static_cast<double>(i) * kFolderRowHeight - folderScroll_;
        const double rowBottom = rowTop + kFolderRowHeight;
        if (rowBottom < list.t || rowTop > list.b) continue;
        const FolderEntry& entry = folderEntries_[static_cast<size_t>(i)];
        const bool hovered = (folderHoverRow_ == i);
        if (hovered) {
            FillRoundedRect(cr_, list.l + 3.0, rowTop + 1.0,
                            list.r - 3.0 - rightPad + 4.0, rowBottom - 1.0, 4.0,
                            Color::SurfaceLight);
        }
        const uint32_t iconColor = entry.isParent
                                       ? (hovered ? Color::Lavender : Color::TextSecondary)
                                       : (hovered ? Color::Lavender : Color::Sky);
        const double ix = list.l + 14.0;
        const double iy = rowTop + 10.0;
        FillRoundedRect(cr_, ix, iy, ix + 9.0, iy + 5.0, 1.5, iconColor, 0.9);
        FillRoundedRect(cr_, ix, iy + 3.0, ix + 19.0, iy + 14.0, 2.5, iconColor, 0.9);

        cairo_save(cr_);
        cairo_rectangle(cr_, list.l + 42.0, rowTop, list.r - 42.0 - rightPad - 4.0,
                        kFolderRowHeight);
        cairo_clip(cr_);
        text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 16.0,
                                        entry.isParent ? Color::TextSecondary
                                                       : Color::TextPrimary,
                                        HAlign::Left, VAlign::Middle),
                         entry.isParent ? ".." : entry.name, list.l + 42.0, rowTop,
                         list.r - 30.0, rowBottom);
        cairo_restore(cr_);
    }

    if (needScroll) {
        const double trackL = list.r - 16.0;
        const double trackR = list.r - 7.0;
        const double trackT = list.t + 5.0;
        const double trackB = list.b - 5.0;
        const double trackH = trackB - trackT;
        const double viewH = list.height() - 2.0 * kFolderListPad;
        const double maxScroll =
            static_cast<double>(entryCount - visibleRows) * kFolderRowHeight;
        const double totalH = viewH + maxScroll;
        const double thumbH = std::max(24.0, trackH * (viewH / totalH));
        const double frac = maxScroll > 0.0
                                ? std::max(0.0, std::min(1.0, folderScroll_ / maxScroll))
                                : 0.0;
        const double thumbT = trackT + (trackH - thumbH) * frac;
        FillRoundedRect(cr_, trackL, trackT, trackR, trackB, 4.5, Color::ProgressBg, 0.9);
        FillRoundedRect(cr_, trackL, thumbT, trackR, thumbT + thumbH, 4.5,
                        Color::TextSecondary, 0.65);
    }
    cairo_restore(cr_);

    // Footer hint and buttons.
    const std::string targetPreview =
        folderCwd_ == "/" ? "Install location: /Nirqoba"
                          : "Install location: " + folderCwd_ + "/Nirqoba";
    cairo_save(cr_);
    cairo_rectangle(cr_, panel.l + 28.0, confirm.t, cancel.l - 12.0 - (panel.l + 28.0),
                    confirm.height());
    cairo_clip(cr_);
    text_->draw_text(cr_, MakeStyle(FontWeight::Regular, 14.0, Color::TextMuted,
                                    HAlign::Left, VAlign::Middle),
                     targetPreview, panel.l + 28.0, confirm.t, cancel.l - 12.0,
                     confirm.b);
    cairo_restore(cr_);

    DrawButton(cancel, modal_.cancelLabel, false, false, modalHoverCancel_, false,
               6.0, 16.0);
    DrawButton(confirm, modal_.confirmLabel, true, false, modalHoverConfirm_, false,
               6.0, 16.0);
}

// ==== IMPLEMENTATION ====

// ---------------------------------------------------------------------------
// Button and cursor helpers
// ---------------------------------------------------------------------------

std::string InstallerApp::NextButtonLabel() const {
    if (page_ == Page::Finish) return "Finish";
    if (page_ == Page::Options) return "Install";
    return "Next";
}

std::string InstallerApp::CancelButtonLabel() const {
    return page_ == Page::Finish ? "Close" : "Cancel";
}

bool InstallerApp::IsButtonEnabled(ButtonId id) const {
    switch (id) {
        case ButtonId::Next:
            return page_ != Page::Installing;
        case ButtonId::Back:
            return page_ == Page::License || page_ == Page::Options;
        case ButtonId::Cancel:
            return true;
        case ButtonId::Browse:
            return page_ == Page::Options && transition_ >= 1.0;
        default:
            return false;
    }
}

Rect InstallerApp::ButtonRect(ButtonId id) const {
    switch (id) {
        case ButtonId::Next: return NextButtonRect();
        case ButtonId::Back: return BackButtonRect();
        case ButtonId::Cancel: return CancelButtonRect();
        case ButtonId::Browse: return BrowseButtonRect();
        default: return Rect{};
    }
}

void InstallerApp::ExecuteButton(ButtonId id) {
    switch (id) {
        case ButtonId::Next: GoNext(); break;
        case ButtonId::Back: GoPrev(); break;
        case ButtonId::Cancel:
            if (page_ == Page::Finish) {
                CloseWindowNow();
            } else {
                RequestClose();
            }
            break;
        case ButtonId::Browse: OpenFolderBrowser(); break;
        default: break;
    }
}

void InstallerApp::SetCursor(Cursor cursor) {
    if (!dpy_ || !win_ || cursor == 0) return;
    if (cursor == currentCursor_) return;
    XDefineCursor(dpy_, win_, cursor);
    currentCursor_ = cursor;
    XFlush(dpy_);
}

void InstallerApp::UpdateHoverCursor() {
    if (!dpy_) return;
    Cursor desired = cursorArrow_;
    if (draggingWindow_) {
        desired = cursorMove_;
    } else if (modal_.type == ModalType::Folder) {
        if (modalHoverConfirm_ || modalHoverCancel_ || folderHoverRow_ >= 0) {
            desired = cursorHand_;
        }
    } else if (modal_.type != ModalType::None) {
        if (modalHoverConfirm_ || modalHoverCancel_) desired = cursorHand_;
    } else if (hoveredButton_ != ButtonId::None ||
               hoverOptCard_ != 0) {
        desired = cursorHand_;
    }
    if (modal_.type == ModalType::None && hoveredButton_ == ButtonId::None &&
        hoverOptCard_ == 0 && page_ == Page::Options && transition_ >= 1.0) {
        const Rect editBox{kSidebarW + 40.0, (kTitlebarH + 32.0) + 120.0 + 42.0,
                           kWindowW - 40.0 - 154.0, (kTitlebarH + 32.0) + 120.0 + 42.0 + 52.0};
        if (editBox.contains(mouseX_, mouseY_)) desired = cursorText_;
    }
    SetCursor(desired);
}

// ---------------------------------------------------------------------------
// X11 input events
// ---------------------------------------------------------------------------

void InstallerApp::HandleEvent(XEvent& ev) {
    switch (ev.type) {
        case Expose:
            dirty_ = true;
            break;
        case MapNotify:
            dirty_ = true;
            break;
        case ButtonPress:
            OnButtonPress(ev.xbutton);
            break;
        case ButtonRelease:
            OnButtonRelease(ev.xbutton);
            break;
        case MotionNotify:
            OnMotion(ev.xmotion);
            break;
        case LeaveNotify:
            OnLeave();
            break;
        case KeyPress:
            OnKeyPress(ev.xkey);
            break;
        case SelectionRequest:
            OnSelectionRequest(ev.xselectionrequest);
            break;
        case SelectionNotify:
            OnSelectionNotify(ev.xselection);
            break;
        case ClientMessage:
            if (static_cast<Atom>(ev.xclient.data.l[0]) == wmDelete_) {
                RequestClose();
            }
            break;
        case DestroyNotify:
            running_ = false;
            break;
        default:
            break;
    }
}

void InstallerApp::OnButtonPress(const XButtonEvent& ev) {
    mouseX_ = ev.x;
    mouseY_ = ev.y;
    if (ev.button == Button4 || ev.button == Button5) {
        OnWheel(ev.button, ev.x, ev.y);
        return;
    }
    if (ev.button != Button1) return;

    if (modal_.type != ModalType::None) {
        HandleModalClick(ev.x, ev.y);
        UpdateHoverCursor();
        return;
    }

    // Title bar controls and drag region.
    if (ev.y >= 0 && ev.y <= kTitlebarH) {
        if (ev.x >= kWindowW - 48) {
            RequestClose();
            return;
        }
        if (ev.x >= kWindowW - 96 && ev.x < kWindowW - 48) {
            XIconifyWindow(dpy_, win_, screen_);
            XFlush(dpy_);
            return;
        }
        int rootX = 0, rootY = 0;
        Window child = 0;
        XTranslateCoordinates(dpy_, win_, root_, 0, 0, &rootX, &rootY, &child);
        draggingWindow_ = true;
        dragOffsetX_ = ev.x_root - rootX;
        dragOffsetY_ = ev.y_root - rootY;
        SetCursor(cursorMove_);
        return;
    }

    // Footer buttons and the Browse button sit above all page content.
    const ButtonId candidates[] = {ButtonId::Cancel, ButtonId::Back,
                                   ButtonId::Next, ButtonId::Browse};
    for (ButtonId id : candidates) {
        if (IsButtonEnabled(id) && ButtonRect(id).contains(ev.x, ev.y)) {
            pressedButton_ = id;
            dirty_ = true;
            return;
        }
    }

    if (page_ == Page::Options) {
        Rect card1, card2;
        OptionCardRect(1, card1);
        OptionCardRect(2, card2);
        if (card1.contains(ev.x, ev.y)) {
            ToggleAddToPath();
            return;
        }
        if (card2.contains(ev.x, ev.y)) {
            TogglePerUser();
            return;
        }
        if (transition_ >= 1.0) {
            const Rect editBox{kSidebarW + 40.0, (kTitlebarH + 32.0) + 120.0 + 42.0,
                               kWindowW - 40.0 - 154.0,
                               (kTitlebarH + 32.0) + 120.0 + 42.0 + 52.0};
            if (editBox.contains(ev.x, ev.y)) {
                pathFocus_ = true;
                pathCaret_ = HitTestPath(ev.x);
                pathAnchor_ = pathCaret_;
                lastCaretActivity_ = Clock::now();
                EnsurePathCaretVisible();
                UpdateHoverCursor();
                dirty_ = true;
                return;
            }
        }
        if (pathFocus_) {
            pathFocus_ = false;
            dirty_ = true;
        }
        UpdateHoverCursor();
        return;
    }

    if (page_ == Page::License && transition_ >= 1.0) {
        const LicenseMetrics m = GetLicenseMetrics();
        if (m.hasThumb && ev.x >= m.trackL - 4.0 && ev.x <= m.trackR + 4.0 &&
            ev.y >= m.trackT && ev.y <= m.trackB) {
            if (ev.y >= m.thumbT && ev.y <= m.thumbB) {
                licenseThumbDrag_ = true;
                licenseDragGrab_ = ev.y - m.thumbT;
            } else {
                const double viewH = 738.0 - 204.0;
                licenseScroll_ += (ev.y < m.thumbT ? -1.0 : 1.0) * viewH * 0.9;
                ClampLicenseScroll();
            }
            dirty_ = true;
            return;
        }
    }
}

void InstallerApp::OnButtonRelease(const XButtonEvent& ev) {
    if (ev.button != Button1) return;
    mouseX_ = ev.x;
    mouseY_ = ev.y;
    if (draggingWindow_) {
        draggingWindow_ = false;
        UpdateHoverCursor();
        return;
    }
    if (licenseThumbDrag_) {
        licenseThumbDrag_ = false;
        dirty_ = true;
        return;
    }
    if (modal_.type != ModalType::None) {
        pressedButton_ = ButtonId::None;
        return;
    }
    const ButtonId id = pressedButton_;
    pressedButton_ = ButtonId::None;
    dirty_ = true;
    if (id == ButtonId::None) return;
    if (IsButtonEnabled(id) && ButtonRect(id).contains(ev.x, ev.y)) {
        ExecuteButton(id);
    }
}

void InstallerApp::OnMotion(const XMotionEvent& ev) {
    mouseX_ = ev.x;
    mouseY_ = ev.y;

    if (draggingWindow_) {
        const int newX = static_cast<int>(ev.x_root - dragOffsetX_);
        const int newY = static_cast<int>(ev.y_root - dragOffsetY_);
        XMoveWindow(dpy_, win_, newX, newY);
        return;
    }

    if (licenseThumbDrag_) {
        const LicenseMetrics m = GetLicenseMetrics();
        if (m.hasThumb) {
            const double trackH = m.trackB - m.trackT;
            const double thumbH = m.thumbB - m.thumbT;
            const double usable = std::max(1.0, trackH - thumbH);
            const double desiredTop = ev.y - licenseDragGrab_;
            const double frac = std::max(0.0, std::min(1.0,
                                       (desiredTop - m.trackT) / usable));
            licenseScroll_ = frac * licenseScrollMax_;
            ClampLicenseScroll();
            dirty_ = true;
        }
        return;
    }

    if (modal_.type != ModalType::None) {
        HandleModalMotion(ev.x, ev.y);
        UpdateHoverCursor();
        return;
    }

    bool changed = false;

    const bool newHoverClose =
        (ev.y >= 0 && ev.y <= kTitlebarH && ev.x >= kWindowW - 48 && ev.x <= kWindowW);
    const bool newHoverMin =
        (ev.y >= 0 && ev.y <= kTitlebarH && ev.x >= kWindowW - 96 && ev.x < kWindowW - 48);
    if (newHoverClose != hoverClose_ || newHoverMin != hoverMin_) {
        hoverClose_ = newHoverClose;
        hoverMin_ = newHoverMin;
        changed = true;
    }

    int newHoverCard = 0;
    if (page_ == Page::Options) {
        Rect card1, card2;
        OptionCardRect(1, card1);
        OptionCardRect(2, card2);
        if (card1.contains(ev.x, ev.y)) newHoverCard = 1;
        else if (card2.contains(ev.x, ev.y)) newHoverCard = 2;
    }
    if (newHoverCard != hoverOptCard_) {
        hoverOptCard_ = newHoverCard;
        changed = true;
    }

    ButtonId newHoverButton = ButtonId::None;
    if (ev.y > kTitlebarH) {
        const ButtonId candidates[] = {ButtonId::Cancel, ButtonId::Back,
                                       ButtonId::Next, ButtonId::Browse};
        for (ButtonId id : candidates) {
            if (IsButtonEnabled(id) && ButtonRect(id).contains(ev.x, ev.y)) {
                newHoverButton = id;
                break;
            }
        }
    }
    if (newHoverButton != hoveredButton_) {
        hoveredButton_ = newHoverButton;
        changed = true;
    }

    if (changed) dirty_ = true;
    UpdateHoverCursor();
}

void InstallerApp::OnLeave() {
    mouseX_ = -1.0;
    mouseY_ = -1.0;
    if (hoverClose_ || hoverMin_ || hoverOptCard_ != 0 ||
        hoveredButton_ != ButtonId::None) {
        hoverClose_ = false;
        hoverMin_ = false;
        hoverOptCard_ = 0;
        hoveredButton_ = ButtonId::None;
        dirty_ = true;
    }
    if (!draggingWindow_) UpdateHoverCursor();
}

void InstallerApp::OnWheel(int button, double x, double y) {
    const int dir = (button == Button4) ? -1 : 1;
    if (modal_.type == ModalType::Folder) {
        Rect panel, list, confirm, cancel;
        GetFolderLayout(panel, list, confirm, cancel);
        const int visible = FolderVisibleRows(list);
        const int hiddenRows =
            std::max(0, static_cast<int>(folderEntries_.size()) - visible);
        const double maxScroll = static_cast<double>(hiddenRows) * kFolderRowHeight;
        folderScroll_ = std::max(0.0, std::min(folderScroll_ + dir * 3.0 * kFolderRowHeight,
                                              maxScroll));
        HandleModalMotion(x, y);
        dirty_ = true;
        return;
    }
    if (modal_.type != ModalType::None) return;
    if (page_ == Page::License && transition_ >= 1.0 &&
        Rect{340.0, 192.0, 1510.0, 750.0}.contains(x, y)) {
        licenseScroll_ += dir * 3.0 * licenseLineHeight_;
        ClampLicenseScroll();
        dirty_ = true;
    }
}

void InstallerApp::OnKeyPress(const XKeyEvent& ev) {
    XKeyEvent key = ev;
    const KeySym ks = XLookupKeysym(&key, 0);
    char textBuf[64] = {};
    int textLen = 0;
    if (xic_) {
        Status status = XLookupNone;
        KeySym dummy = NoSymbol;
        textLen = Xutf8LookupString(xic_, &key, textBuf, sizeof(textBuf) - 1,
                                    &dummy, &status);
        if (status == XBufferOverflow) textLen = 0;
    } else {
        KeySym dummy = NoSymbol;
        textLen = XLookupString(&key, textBuf, sizeof(textBuf) - 1, &dummy, nullptr);
    }
    if (textLen < 0) textLen = 0;
    textBuf[std::min<int>(textLen, static_cast<int>(sizeof(textBuf)) - 1)] = '\0';

    const bool isEnter = (ks == XK_Return || ks == XK_KP_Enter);

    if (modal_.type != ModalType::None) {
        if (modal_.type == ModalType::Folder) {
            if (ks == XK_Escape) {
                CloseModal();
                return;
            }
            if (isEnter) {
                Rect panel, list, confirm, cancel;
                GetFolderLayout(panel, list, confirm, cancel);
                HandleModalClick(confirm.l + 2.0, confirm.t + 2.0);
            }
            return;
        }
        if (ks == XK_Escape) {
            CloseModal();
            return;
        }
        if (isEnter || (ks == XK_space && modal_.type != ModalType::Confirm)) {
            const ComputedModalLayout layout = ComputeModalLayout(modal_, *text_);
            HandleModalClick(layout.confirm.l + 2.0, layout.confirm.t + 2.0);
        }
        return;
    }

    if (ks == XK_Escape) {
        RequestClose();
        return;
    }
    if (page_ == Page::Installing) return;
    if (page_ == Page::Finish) {
        if (isEnter) CloseWindowNow();
        return;
    }

    if (page_ == Page::License && transition_ >= 1.0) {
        const double viewH = 738.0 - 204.0;
        bool handled = true;
        switch (ks) {
            case XK_Up: licenseScroll_ -= licenseLineHeight_ * 2.0; break;
            case XK_Down: licenseScroll_ += licenseLineHeight_ * 2.0; break;
            case XK_Prior: licenseScroll_ -= viewH * 0.9; break;
            case XK_Next:
            case XK_space: licenseScroll_ += viewH * 0.9; break;
            case XK_Home: licenseScroll_ = 0.0; break;
            case XK_End: licenseScroll_ = licenseScrollMax_; break;
            default: handled = false; break;
        }
        if (handled) {
            ClampLicenseScroll();
            dirty_ = true;
            return;
        }
    }

    if ((page_ == Page::Welcome || page_ == Page::License) && isEnter) {
        GoNext();
        return;
    }

    if (page_ == Page::Options) {
        if (pathFocus_ && transition_ >= 1.0) {
            const bool ctrl = (ev.state & ControlMask) != 0;
            const bool shift = (ev.state & ShiftMask) != 0;
            if (ctrl) {
                KeySym lower = ks;
                if (lower >= 'A' && lower <= 'Z') {
                    lower = static_cast<KeySym>(lower - 'A' + 'a');
                }
                switch (lower) {
                    case XK_a:
                        pathAnchor_ = 0;
                        pathCaret_ = pathBuffer_.size();
                        lastCaretActivity_ = Clock::now();
                        EnsurePathCaretVisible();
                        dirty_ = true;
                        return;
                    case XK_c: CopyPathSelection(false); return;
                    case XK_x: CopyPathSelection(true); return;
                    case XK_v: RequestClipboardPaste(); return;
                    case XK_Left: MovePathWord(true, shift); return;
                    case XK_Right: MovePathWord(false, shift); return;
                    default: return;
                }
            }
            if (ks == XK_BackSpace) {
                BackspacePath();
                return;
            }
            if (ks == XK_Delete) {
                DeletePathForward();
                return;
            }
            if (ks == XK_Left) {
                MovePathCaret(PrevUtf8Position(pathBuffer_, pathCaret_), shift);
                return;
            }
            if (ks == XK_Right) {
                MovePathCaret(NextUtf8Position(pathBuffer_, pathCaret_), shift);
                return;
            }
            if (ks == XK_Home) {
                MovePathCaret(0, shift);
                return;
            }
            if (ks == XK_End) {
                MovePathCaret(pathBuffer_.size(), shift);
                return;
            }
            if (ks == XK_Tab) {
                pathFocus_ = false;
                dirty_ = true;
                UpdateHoverCursor();
                return;
            }
            if (isEnter) {
                GoNext();
                return;
            }
            if ((ev.state & (Mod1Mask | Mod4Mask | ControlMask)) == 0 &&
                textLen > 0 && static_cast<unsigned char>(textBuf[0]) >= 0x20) {
                InsertPathText(std::string(textBuf, static_cast<size_t>(textLen)));
            }
            return;
        }
        if (isEnter) {
            GoNext();
        }
    }
}

void InstallerApp::OnSelectionRequest(const XSelectionRequestEvent& ev) {
    XSelectionEvent notify {};
    notify.type = SelectionNotify;
    notify.display = ev.display;
    notify.requestor = ev.requestor;
    notify.selection = ev.selection;
    notify.target = ev.target;
    notify.time = ev.time;
    notify.property = None;

    const Atom prop = ev.property != None ? ev.property : ev.target;
    if (ev.selection == clipboardAtom_ && ev.target == targetsAtom_) {
        Atom targets[4] = {targetsAtom_, utf8Atom_, textPlainUtf8Atom_, textAtom_};
        XChangeProperty(dpy_, ev.requestor, prop, XA_ATOM, 32, PropModeReplace,
                        reinterpret_cast<const unsigned char*>(targets), 4);
        notify.property = prop;
    } else if (ev.selection == clipboardAtom_ &&
               (ev.target == utf8Atom_ || ev.target == XA_STRING ||
                ev.target == textAtom_ || ev.target == textPlainAtom_ ||
                ev.target == textPlainUtf8Atom_)) {
        const Atom type = (ev.target == XA_STRING) ? XA_STRING : utf8Atom_;
        XChangeProperty(dpy_, ev.requestor, prop, type, 8, PropModeReplace,
                        reinterpret_cast<const unsigned char*>(clipboard_.data()),
                        static_cast<int>(clipboard_.size()));
        notify.property = prop;
    }
    XSendEvent(dpy_, ev.requestor, False, 0, reinterpret_cast<XEvent*>(&notify));
    XFlush(dpy_);
}

void InstallerApp::OnSelectionNotify(const XSelectionEvent& ev) {
    if (ev.property == None || modal_.type != ModalType::None) return;
    if (page_ != Page::Options || !pathFocus_) return;
    Atom actualType = None;
    int actualFormat = 0;
    unsigned long nitems = 0;
    unsigned long bytesAfter = 0;
    unsigned char* data = nullptr;
    const int result = XGetWindowProperty(
        dpy_, win_, ev.property, 0, 1024, True, AnyPropertyType, &actualType,
        &actualFormat, &nitems, &bytesAfter, &data);
    if (result == Success && data && actualFormat == 8 && nitems > 0) {
        const size_t len = std::min<size_t>(nitems, 8192);
        InsertPathText(std::string(reinterpret_cast<const char*>(data), len));
    }
    if (data) XFree(data);
}

// ---------------------------------------------------------------------------
// Tick and main loop
// ---------------------------------------------------------------------------

void InstallerApp::Tick(double dt) {
    if (dt < 0.0) dt = 0.0;
    if (dt > 0.25) dt = 0.25;
    animT_ += dt;
    if (transition_ < 1.0) {
        transition_ = std::min(1.0, transition_ + dt / 0.16);
        if (transition_ >= 1.0) {
            transition_ = 1.0;
            dirty_ = true;
        }
    }
    if (page_ == Page::Options && pathFocus_ && modal_.type == ModalType::None) {
        const bool blink = CaretBlinkOn();
        if (blink != caretBlinkVisible_) {
            caretBlinkVisible_ = blink;
            dirty_ = true;
        }
    } else if (!caretBlinkVisible_) {
        caretBlinkVisible_ = true;
    }
}

void InstallerApp::Run() {
    running_ = true;
    dirty_ = true;
    lastTick_ = Clock::now();

    while (running_) {
        ProcessWorkerEvents();
        if (!running_) break;

        while (running_ && XPending(dpy_) > 0) {
            XEvent ev {};
            XNextEvent(dpy_, &ev);
            if (xic_ && XFilterEvent(&ev, win_)) continue;
            HandleEvent(ev);
        }
        if (!running_) break;

        ProcessWorkerEvents();
        if (!running_) break;

        const Clock::time_point now = Clock::now();
        const double dt = std::chrono::duration<double>(now - lastTick_).count();
        lastTick_ = now;
        Tick(dt);

        const bool animating = installing_ || transition_ < 1.0;
        if (dirty_ || animating) {
            Render();
            dirty_ = false;
        }

        struct pollfd pfd {};
        pfd.fd = ConnectionNumber(dpy_);
        pfd.events = POLLIN;
        const int timeoutMs = animating ? 16 : 80;
        const int pollResult = ::poll(&pfd, 1, timeoutMs);
        if (pollResult < 0 && errno != EINTR) break;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_ALL, "");

    std::string payloadPath;
    std::string verifyPath;
    std::string installRoot;
    bool checkOnly = false;
    bool showVersion = false;
    bool showHelp = false;
    bool noPath = false;
    bool perUserFlag = false;
    bool perUserExplicit = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--payload" || arg == "-p") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Nirqoba Setup: %s requires a payload path.\n",
                             arg.c_str());
                return 2;
            }
            payloadPath = argv[++i];
        } else if (arg == "--verify") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Nirqoba Setup: --verify requires an installation directory.\n");
                return 2;
            }
            verifyPath = argv[++i];
        } else if (arg == "--install") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Nirqoba Setup: --install requires an installation directory.\n");
                return 2;
            }
            installRoot = argv[++i];
        } else if (arg == "--no-path") {
            noPath = true;
        } else if (arg == "--per-user") {
            perUserFlag = true;
            perUserExplicit = true;
        } else if (arg == "--check-payload") {
            checkOnly = true;
        } else if (arg == "--version" || arg == "-V") {
            showVersion = true;
        } else if (arg == "--help" || arg == "-h") {
            showHelp = true;
        } else {
            std::fprintf(stderr, "Nirqoba Setup: unexpected argument '%s'.\n",
                         arg.c_str());
            return 2;
        }
    }

    if (showHelp) {
        std::printf(
            "Nirqoba Setup %s\n"
            "Usage: NirqobaSetup [options]\n\n"
            "Options:\n"
            "  --payload, -p <file>   Use a standalone NRQB payload file instead of\n"
            "                         the payload embedded in this executable.\n"
            "  --check-payload        Validate the payload (embedded or from --payload),\n"
            "                         print a summary, and exit without opening a window.\n"
            "  --install <dir>        Install to <dir> without opening a window, then run\n"
            "                         the feature sanity check against the installed files.\n"
            "  --verify <dir>         Run only the feature sanity check against an existing\n"
            "                         installation at <dir> and exit (no payload needed).\n"
            "  --no-path              With --install: do not modify PATH or shell profiles.\n"
            "  --per-user             With --install: register per-user PATH/uninstaller\n"
            "                         entries instead of system-wide ones.\n"
            "  --version, -V          Print the installer version and exit.\n"
            "  --help, -h             Show this help text.\n",
            assets::kVersion);
        return 0;
    }
    if (showVersion) {
        std::printf("Nirqoba Setup %s\n", assets::kVersion);
        return 0;
    }

    if (!verifyPath.empty() && !installRoot.empty()) {
        std::fprintf(stderr, "Nirqoba Setup: --verify and --install cannot be used together.\n");
        return 2;
    }
    if (verifyPath.empty() && installRoot.empty() && (noPath || perUserExplicit)) {
        std::fprintf(stderr, "Nirqoba Setup: --no-path and --per-user require --install.\n");
        return 2;
    }

    if (!verifyPath.empty()) {
        auto onProgress = [](int percent, const std::string& status) {
            std::printf("[verify %3d%%] %s\n", percent, status.c_str());
            std::fflush(stdout);
        };
        auto isCancelled = []() { return false; };
        std::string summary;
        std::string verifyError;
        const bool ok = installer::RunSanityChecks(
            verifyPath, onProgress, isCancelled, summary, verifyError);
        if (!summary.empty()) {
            std::fputs(summary.c_str(), stdout);
        }
        if (!ok) {
            std::fprintf(stderr, "Nirqoba Setup: sanity check failed: %s\n",
                         verifyError.c_str());
            return 1;
        }
        std::printf("Sanity check passed: all features work.\n");
        return 0;
    }

    installer::PayloadReader reader;
    std::string error;
    bool loaded = false;
    if (!payloadPath.empty()) {
        loaded = reader.LoadFile(payloadPath, error);
    } else {
        loaded = reader.LoadEmbedded(error);
        if (!loaded && error.find("does not contain") != std::string::npos) {
            error += " This development build has no embedded payload; pass "
                     "--payload <dist/payload.bin> or build via 'make package'.";
        }
    }
    if (!loaded) {
        std::fprintf(stderr, "Nirqoba Setup: %s\n", error.c_str());
        return 1;
    }

    installer::PayloadInfo info;
    if (!installer::InspectPayload(reader.view().data, reader.view().size, &info, error)) {
        std::fprintf(stderr, "Nirqoba Setup: %s\n", error.c_str());
        return 1;
    }
    if (checkOnly) {
        std::printf("Payload OK (%s): %u files, %llu bytes\n",
                    reader.source().c_str(), info.file_count,
                    static_cast<unsigned long long>(info.total_bytes));
        return 0;
    }

    if (!installRoot.empty()) {
        installer::InstallOptions options;
        options.install_root = installRoot;
        options.add_to_path = !noPath;
        options.per_user = perUserExplicit ? perUserFlag : !installer::IsElevated();
        options.version = assets::kVersion;
        options.run_sanity_check = true;

        auto onProgress = [](int percent, const std::string& status) {
            std::printf("[%3d%%] %s\n", percent, status.c_str());
            std::fflush(stdout);
        };
        auto isCancelled = []() { return false; };
        std::string installError;
        const installer::InstallOutcome outcome = installer::InstallNirqoba(
            reader.view().data, reader.view().size, options, onProgress,
            isCancelled, installError);
        if (outcome == installer::InstallOutcome::Completed) {
            std::printf("Nirqoba installed to %s\n", installRoot.c_str());
            return 0;
        }
        if (outcome == installer::InstallOutcome::Cancelled) {
            std::fprintf(stderr, "Nirqoba Setup: installation cancelled.\n");
            return 130;
        }
        std::fprintf(stderr, "Nirqoba Setup: %s\n",
                     installError.empty() ? "installation failed." : installError.c_str());
        return 1;
    }

    InstallerApp app;
    if (!app.Initialize(reader.view(), reader.source(), error)) {
        std::fprintf(stderr, "Nirqoba Setup: %s\n", error.c_str());
        return 1;
    }
    app.Run();
    return 0;
}
