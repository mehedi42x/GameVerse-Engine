#include "gv/desktop/window.hpp"

#if defined(__linux__) && defined(GV_DESKTOP_X11)
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#define GV_HAVE_X11 1
#endif

namespace gv::desktop {
namespace {

#ifdef GV_HAVE_X11
Key keyForKeysym(KeySym ks) {
  if (ks >= XK_a && ks <= XK_z) return Key(int(Key::A) + int(ks - XK_a));
  if (ks >= XK_A && ks <= XK_Z) return Key(int(Key::A) + int(ks - XK_A));
  if (ks >= XK_0 && ks <= XK_9) return Key(int(Key::Num0) + int(ks - XK_0));
  if (ks >= XK_F1 && ks <= XK_F12) return Key(int(Key::F1) + int(ks - XK_F1));
  switch (ks) {
    case XK_Escape: return Key::Escape;
    case XK_space: return Key::Space;
    case XK_Return: case XK_KP_Enter: return Key::Enter;
    case XK_Tab: return Key::Tab;
    case XK_BackSpace: return Key::Backspace;
    case XK_Delete: return Key::Delete;
    case XK_Insert: return Key::Insert;
    case XK_Left: return Key::Left;
    case XK_Right: return Key::Right;
    case XK_Up: return Key::Up;
    case XK_Down: return Key::Down;
    case XK_Home: return Key::Home;
    case XK_End: return Key::End;
    case XK_Prior: return Key::PageUp;
    case XK_Next: return Key::PageDown;
    case XK_Shift_L: return Key::ShiftL;
    case XK_Shift_R: return Key::ShiftR;
    case XK_Control_L: return Key::CtrlL;
    case XK_Control_R: return Key::CtrlR;
    case XK_Alt_L: return Key::AltL;
    case XK_Alt_R: return Key::AltR;
    case XK_Super_L: return Key::SuperL;
    case XK_Super_R: return Key::SuperR;
    case XK_minus: return Key::Minus;
    case XK_equal: return Key::Equal;
    case XK_bracketleft: return Key::BracketL;
    case XK_bracketright: return Key::BracketR;
    case XK_semicolon: return Key::Semicolon;
    case XK_apostrophe: return Key::Apostrophe;
    case XK_comma: return Key::Comma;
    case XK_period: return Key::Period;
    case XK_slash: return Key::Slash;
    case XK_backslash: return Key::Backslash;
    case XK_grave: return Key::Grave;
    default: return Key::Unknown;
  }
}

class X11Window : public IWindow {
 public:
  explicit X11Window(WindowConfig cfg) : cfg_(std::move(cfg)) {}
  ~X11Window() override { destroy(); }

  bool init(std::string& error) {
    display_ = XOpenDisplay(nullptr);
    if (!display_) {
      error = "XOpenDisplay failed (no DISPLAY / X server)";
      return false;
    }
    int screen = DefaultScreen(display_);
    window_ = XCreateSimpleWindow(
        display_, RootWindow(display_, screen), 0, 0,
        unsigned(std::max(cfg_.width, 1)), unsigned(std::max(cfg_.height, 1)),
        0, BlackPixel(display_, screen), BlackPixel(display_, screen));
    XStoreName(display_, window_, cfg_.title.c_str());
    wmDelete_ = XInternAtom(display_, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display_, window_, &wmDelete_, 1);
    if (!cfg_.resizable) {
      XSizeHints hints{};
      hints.flags = PMinSize | PMaxSize;
      hints.min_width = hints.max_width = cfg_.width;
      hints.min_height = hints.max_height = cfg_.height;
      XSetWMNormalHints(display_, window_, &hints);
    }
    if (cfg_.fullscreen) {
      Atom state = XInternAtom(display_, "_NET_WM_STATE", False);
      Atom full = XInternAtom(display_, "_NET_WM_STATE_FULLSCREEN", False);
      XChangeProperty(display_, window_, state, XA_ATOM, 32,
                      PropModeReplace,
                      reinterpret_cast<unsigned char*>(&full), 1);
    }
    XSelectInput(display_, window_,
                 ExposureMask | StructureNotifyMask | KeyPressMask |
                     KeyReleaseMask | ButtonPressMask | ButtonReleaseMask |
                     PointerMotionMask | FocusChangeMask);
    XMapWindow(display_, window_);
    XFlush(display_);
    open_ = true;
    return true;
  }

  bool pollEvents(std::vector<WindowEvent>& out) override {
    if (!display_) return false;
    while (XPending(display_) > 0) {
      XEvent ev;
      XNextEvent(display_, &ev);
      WindowEvent e;
      switch (ev.type) {
        case ClientMessage:
          if (Atom(ev.xclient.data.l[0]) == wmDelete_) {
            e.type = WindowEventType::CloseRequested;
            out.push_back(e);
            open_ = false;
          }
          break;
        case ConfigureNotify:
          if (ev.xconfigure.width != cfg_.width ||
              ev.xconfigure.height != cfg_.height) {
            cfg_.width = ev.xconfigure.width;
            cfg_.height = ev.xconfigure.height;
            e.type = WindowEventType::Resized;
            e.width = cfg_.width;
            e.height = cfg_.height;
            out.push_back(e);
          }
          break;
        case FocusIn:
          focused_ = true;
          e.type = WindowEventType::FocusGained;
          out.push_back(e);
          break;
        case FocusOut:
          focused_ = false;
          e.type = WindowEventType::FocusLost;
          out.push_back(e);
          break;
        case KeyPress:
        case KeyRelease: {
          KeySym ks = XLookupKeysym(&ev.xkey, 0);
          e.type = ev.type == KeyPress ? WindowEventType::KeyDown
                                       : WindowEventType::KeyUp;
          e.key = keyForKeysym(ks);
          // X auto-repeat sends release+press pairs; mark press repeat
          // when the previous event was a release of the same key/time.
          e.repeat = ev.type == KeyPress && lastReleaseKey_ == e.key &&
                     ev.xkey.time == lastReleaseTime_;
          if (ev.type == KeyRelease) {
            lastReleaseKey_ = e.key;
            lastReleaseTime_ = ev.xkey.time;
          }
          out.push_back(e);
          break;
        }
        case MotionNotify:
          e.type = WindowEventType::MouseMove;
          e.x = float(ev.xmotion.x);
          e.y = float(ev.xmotion.y);
          out.push_back(e);
          break;
        case ButtonPress:
        case ButtonRelease: {
          unsigned b = ev.xbutton.button;
          e.x = float(ev.xbutton.x);
          e.y = float(ev.xbutton.y);
          if (b == 4 || b == 5) {  // wheel up/down
            if (ev.type == ButtonPress) {
              e.type = WindowEventType::MouseWheel;
              e.wheel = b == 4 ? 1.f : -1.f;
              out.push_back(e);
            }
            break;
          }
          e.type = ev.type == ButtonPress
                       ? WindowEventType::MouseButtonDown
                       : WindowEventType::MouseButtonUp;
          e.button = b == 1   ? MouseButton::Left
                     : b == 2 ? MouseButton::Middle
                     : b == 3 ? MouseButton::Right
                     : b == 8 ? MouseButton::X1
                              : MouseButton::X2;
          out.push_back(e);
          break;
        }
        default:
          break;
      }
    }
    return open_;
  }

  bool isOpen() const override { return open_; }
  void close() override { open_ = false; }
  int width() const override { return cfg_.width; }
  int height() const override { return cfg_.height; }
  bool focused() const override { return focused_; }
  NativeWindowHandle nativeHandle() const override {
    return {NativeWindowKind::X11, display_,
            std::uintptr_t(window_)};
  }
  const char* backendName() const override { return "x11"; }

 private:
  void destroy() {
    if (display_) {
      if (window_) XDestroyWindow(display_, window_);
      XCloseDisplay(display_);
      display_ = nullptr;
      window_ = 0;
    }
  }
  WindowConfig cfg_;
  Display* display_ = nullptr;
  Window window_ = 0;
  Atom wmDelete_ = 0;
  bool open_ = false;
  bool focused_ = false;
  Key lastReleaseKey_ = Key::Unknown;
  Time lastReleaseTime_ = 0;
};
#endif  // GV_HAVE_X11

}  // namespace

runtime::Result<std::unique_ptr<IWindow>> createWindow(
    const WindowConfig& cfg) {
  if (cfg.width <= 0 || cfg.height <= 0)
    return runtime::Error::make(runtime::ErrorCode::InvalidArgument,
                                "window size must be positive");
#ifdef GV_HAVE_X11
  auto window = std::make_unique<X11Window>(cfg);
  std::string error;
  if (!window->init(error))
    return runtime::Error::make(runtime::ErrorCode::Unavailable, error);
  return std::unique_ptr<IWindow>(std::move(window));
#elif defined(_WIN32)
  (void)cfg;
  return runtime::Error::make(runtime::ErrorCode::Unavailable,
                              "Win32 window backend not implemented yet");
#elif defined(__APPLE__)
  (void)cfg;
  return runtime::Error::make(runtime::ErrorCode::Unavailable,
                              "Cocoa window backend not implemented yet");
#else
  (void)cfg;
  return runtime::Error::make(
      runtime::ErrorCode::Unavailable,
      "no desktop window backend in this build (enable GV_DESKTOP_X11)");
#endif
}

}  // namespace gv::desktop
