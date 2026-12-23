// =============================================================================
// Nirqoba Linux Installer - Text Renderer
// Renders embedded Jost (and Jura for the wordmark Lambda) glyphs to Cairo
// with em sizing, wrapping, alignment and line heights.
// =============================================================================
#pragma once

#include <cairo/cairo.h>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "stb_truetype.h"

namespace nirqo::ui {

enum class FontWeight {
    Light = 0,             // Jost Light (300)
    Regular = 1,           // Jost Regular (400)
    SemiBold = 2,          // Jost Medium (500), brand UI labels
    WordmarkLambda = 3,    // Jura Medium (500), wordmark Lambda only
};

enum class HAlign {
    Left,
    Center,
    Right,
};

enum class VAlign {
    Top,
    Middle,
};

struct TextStyle {
    FontWeight weight = FontWeight::Regular;
    double size = 16.0;
    uint32_t rgb = 0xFDFDFE;
    double alpha = 1.0;
    double tracking_em = 0.0;
    HAlign align = HAlign::Left;
    VAlign valign = VAlign::Top;
};

class TextRenderer {
public:
    TextRenderer(const unsigned char* light_data, size_t light_size,
                 const unsigned char* regular_data, size_t regular_size,
                 const unsigned char* semibold_data, size_t semibold_size,
                 const unsigned char* lambda_data, size_t lambda_size);
    ~TextRenderer();

    TextRenderer(const TextRenderer&) = delete;
    TextRenderer& operator=(const TextRenderer&) = delete;

    bool ok() const { return ok_; }

    double ascent(FontWeight weight, double px) const;
    double descent(FontWeight weight, double px) const;
    double line_height(FontWeight weight, double px) const;
    double measure_line(FontWeight weight, double px, const std::string& text,
                        double tracking_em = 0.0) const;

    std::vector<std::string> split_lines(const std::string& text) const;
    std::vector<std::string> wrap_lines(FontWeight weight, double px,
                                        const std::string& text,
                                        double max_width) const;

    void draw_text(cairo_t* cr, const TextStyle& style, const std::string& text,
                   double left, double top, double right, double bottom,
                   bool wrap = false) const;

    void draw_lines(cairo_t* cr, const TextStyle& style,
                    const std::vector<std::string>& lines,
                    double left, double top, double right, double bottom,
                    double scroll = 0.0, bool clip = false) const;

    // Brand wordmark: NIRQOB in Jost Light with 0.16em tracking, followed by
    // Greek capital Lambda (U+039B) in Jura Medium. Centered at cx on baseline.
    double measure_wordmark(double px, double tracking_em = 0.16) const;
    void draw_wordmark(cairo_t* cr, double px, uint32_t rgb, double cx,
                       double baseline, double alpha = 1.0,
                       double tracking_em = 0.16) const;

private:
    struct FontFace {
        stbtt_fontinfo info {};
        std::vector<unsigned char> data;
        int ascent_units = 0;
        int descent_units = 0;
        int line_gap_units = 0;
        bool valid = false;
    };

    struct Glyph {
        std::vector<unsigned char> pixels;
        cairo_surface_t* surface = nullptr;
        int width = 0;
        int height = 0;
        int stride = 0;
        int xoff = 0;
        int yoff = 0;
        double advance = 0.0;
    };

    const FontFace& face(FontWeight weight) const;
    float scale_for(FontWeight weight, double px) const;
    const Glyph& glyph(FontWeight weight, double px, uint32_t codepoint) const;

    FontFace faces_[4];
    bool ok_ = false;
    mutable std::unordered_map<uint64_t, std::unique_ptr<Glyph>> glyph_cache_;
};

// Shared Cairo palette helpers.
void SetColor(cairo_t* cr, uint32_t rgb, double alpha = 1.0);
void RoundedRect(cairo_t* cr, double l, double t, double r, double b,
                 double radius);
void FillRoundedRect(cairo_t* cr, double l, double t, double r, double b,
                     double radius, uint32_t rgb, double alpha = 1.0);
void StrokeRoundedRect(cairo_t* cr, double l, double t, double r, double b,
                       double radius, uint32_t rgb, double alpha = 1.0,
                       double line_width = 1.0);

}  // namespace nirqo::ui
