#include "text_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"

namespace nirqo::ui {
namespace {

constexpr double kPi = 3.14159265358979323846;

void DecodeUtf8(const std::string& text, size_t& index, uint32_t& codepoint) {
    const unsigned char c0 = static_cast<unsigned char>(text[index]);
    if (c0 < 0x80) {
        codepoint = c0;
        index += 1;
        return;
    }
    auto continuation = [&](size_t offset) -> bool {
        if (index + offset >= text.size()) return false;
        return (static_cast<unsigned char>(text[index + offset]) & 0xC0) == 0x80;
    };
    if ((c0 & 0xE0) == 0xC0 && continuation(1)) {
        codepoint = ((c0 & 0x1F) << 6) |
                    (static_cast<unsigned char>(text[index + 1]) & 0x3F);
        if (codepoint >= 0x80) {
            index += 2;
            return;
        }
    } else if ((c0 & 0xF0) == 0xE0 && continuation(1) && continuation(2)) {
        codepoint = ((c0 & 0x0F) << 12) |
                    ((static_cast<unsigned char>(text[index + 1]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(text[index + 2]) & 0x3F);
        if (codepoint >= 0x800) {
            index += 3;
            return;
        }
    } else if ((c0 & 0xF8) == 0xF0 && continuation(1) && continuation(2) &&
               continuation(3)) {
        codepoint = ((c0 & 0x07) << 18) |
                    ((static_cast<unsigned char>(text[index + 1]) & 0x3F) << 12) |
                    ((static_cast<unsigned char>(text[index + 2]) & 0x3F) << 6) |
                    (static_cast<unsigned char>(text[index + 3]) & 0x3F);
        if (codepoint >= 0x10000 && codepoint <= 0x10FFFF) {
            index += 4;
            return;
        }
    }
    codepoint = 0xFFFD;
    index += 1;
}

size_t NextUtf8Index(const std::string& text, size_t index) {
    uint32_t cp = 0;
    DecodeUtf8(text, index, cp);
    return index;
}

std::string StripCarriageReturns(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char ch : text) {
        if (ch == '\r') continue;
        if (ch == '\t') {
            out += "    ";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

}  // namespace

void SetColor(cairo_t* cr, uint32_t rgb, double alpha) {
    const double r = static_cast<double>((rgb >> 16) & 0xFF) / 255.0;
    const double g = static_cast<double>((rgb >> 8) & 0xFF) / 255.0;
    const double b = static_cast<double>(rgb & 0xFF) / 255.0;
    cairo_set_source_rgba(cr, r, g, b, alpha);
}

void RoundedRect(cairo_t* cr, double l, double t, double r, double b,
                 double radius) {
    const double w = r - l;
    const double h = b - t;
    if (w <= 0.0 || h <= 0.0) return;
    const double limit = std::min(w, h) / 2.0;
    const double rad = std::max(0.0, std::min(radius, limit));
    if (rad <= 0.0) {
        cairo_rectangle(cr, l, t, w, h);
        return;
    }
    cairo_new_sub_path(cr);
    cairo_arc(cr, r - rad, t + rad, rad, -kPi / 2.0, 0.0);
    cairo_arc(cr, r - rad, b - rad, rad, 0.0, kPi / 2.0);
    cairo_arc(cr, l + rad, b - rad, rad, kPi / 2.0, kPi);
    cairo_arc(cr, l + rad, t + rad, rad, kPi, 3.0 * kPi / 2.0);
    cairo_close_path(cr);
}

void FillRoundedRect(cairo_t* cr, double l, double t, double r, double b,
                     double radius, uint32_t rgb, double alpha) {
    RoundedRect(cr, l, t, r, b, radius);
    SetColor(cr, rgb, alpha);
    cairo_fill(cr);
}

void StrokeRoundedRect(cairo_t* cr, double l, double t, double r, double b,
                       double radius, uint32_t rgb, double alpha,
                       double line_width) {
    RoundedRect(cr, l, t, r, b, radius);
    SetColor(cr, rgb, alpha);
    cairo_set_line_width(cr, line_width);
    cairo_stroke(cr);
}

TextRenderer::TextRenderer(const unsigned char* light_data, size_t light_size,
                           const unsigned char* regular_data, size_t regular_size,
                           const unsigned char* semibold_data, size_t semibold_size,
                           const unsigned char* lambda_data, size_t lambda_size) {
    const unsigned char* data[4] = {light_data, regular_data, semibold_data,
                                    lambda_data};
    const size_t sizes[4] = {light_size, regular_size, semibold_size, lambda_size};
    ok_ = true;
    for (int i = 0; i < 4; ++i) {
        FontFace& f = faces_[i];
        if (!data[i] || sizes[i] == 0) {
            ok_ = false;
            continue;
        }
        f.data.assign(data[i], data[i] + sizes[i]);
        const int offset = stbtt_GetFontOffsetForIndex(f.data.data(), 0);
        if (offset < 0 || !stbtt_InitFont(&f.info, f.data.data(), offset)) {
            ok_ = false;
            continue;
        }
        stbtt_GetFontVMetrics(&f.info, &f.ascent_units, &f.descent_units,
                              &f.line_gap_units);
        f.valid = true;
    }
}

TextRenderer::~TextRenderer() {
    for (auto& item : glyph_cache_) {
        if (item.second && item.second->surface) {
            cairo_surface_destroy(item.second->surface);
        }
    }
    glyph_cache_.clear();
}

const TextRenderer::FontFace& TextRenderer::face(FontWeight weight) const {
    return faces_[static_cast<int>(weight)];
}

float TextRenderer::scale_for(FontWeight weight, double px) const {
    const FontFace& f = face(weight);
    if (!f.valid || px <= 0.0) return 1.0f;
    return stbtt_ScaleForMappingEmToPixels(&f.info, static_cast<float>(px));
}

double TextRenderer::ascent(FontWeight weight, double px) const {
    const FontFace& f = face(weight);
    return static_cast<double>(f.ascent_units) * scale_for(weight, px);
}

double TextRenderer::descent(FontWeight weight, double px) const {
    const FontFace& f = face(weight);
    return static_cast<double>(f.descent_units) * scale_for(weight, px);
}

double TextRenderer::line_height(FontWeight weight, double px) const {
    const FontFace& f = face(weight);
    const double h = static_cast<double>(f.ascent_units - f.descent_units +
                                         f.line_gap_units) *
                     scale_for(weight, px);
    return h > 0.0 ? h : px * 1.25;
}

const TextRenderer::Glyph& TextRenderer::glyph(FontWeight weight, double px,
                                               uint32_t codepoint) const {
    const int weight_index = static_cast<int>(weight);
    const FontFace& f = faces_[weight_index];
    uint32_t resolved = codepoint;
    if (!stbtt_FindGlyphIndex(&f.info, static_cast<int>(resolved))) {
        resolved = '?';
        if (!stbtt_FindGlyphIndex(&f.info, static_cast<int>(resolved))) {
            resolved = 0;
        }
    }
    const int px_key = static_cast<int>(std::llround(px * 16.0));
    const uint64_t key = (static_cast<uint64_t>(weight_index) << 56) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(px_key)) << 32) |
                         static_cast<uint64_t>(resolved);
    auto found = glyph_cache_.find(key);
    if (found != glyph_cache_.end()) return *found->second;

    auto entry = std::make_unique<Glyph>();
    const float scale = scale_for(weight, px);
    int advance_units = 0;
    int lsb_units = 0;
    stbtt_GetCodepointHMetrics(&f.info, static_cast<int>(resolved), &advance_units,
                               &lsb_units);
    entry->advance = static_cast<double>(advance_units) * static_cast<double>(scale);

    int width = 0;
    int height = 0;
    int xoff = 0;
    int yoff = 0;
    unsigned char* bitmap = stbtt_GetCodepointBitmap(
        &f.info, scale, scale, static_cast<int>(resolved), &width, &height, &xoff,
        &yoff);
    if (bitmap && width > 0 && height > 0) {
        // Cairo's A8 image surfaces require a 4-byte aligned stride; using the
        // packed width makes cairo_image_surface_create_for_data fail with
        // CAIRO_STATUS_INVALID_STRIDE for most glyph widths.
        const int stride = cairo_format_stride_for_width(CAIRO_FORMAT_A8, width);
        if (stride > 0) {
            entry->pixels.assign(static_cast<size_t>(stride) * height, 0);
            for (int row = 0; row < height; ++row) {
                std::memcpy(entry->pixels.data() + static_cast<size_t>(row) * stride,
                            bitmap + static_cast<size_t>(row) * width,
                            static_cast<size_t>(width));
            }
            entry->width = width;
            entry->height = height;
            entry->stride = stride;
            entry->xoff = xoff;
            entry->yoff = yoff;
            entry->surface = cairo_image_surface_create_for_data(
                entry->pixels.data(), CAIRO_FORMAT_A8, width, height, stride);
            if (cairo_surface_status(entry->surface) != CAIRO_STATUS_SUCCESS) {
                cairo_surface_destroy(entry->surface);
                entry->surface = nullptr;
            }
        }
    }
    if (bitmap) stbtt_FreeBitmap(bitmap, f.info.userdata);
    const Glyph& result = *entry;
    glyph_cache_.emplace(key, std::move(entry));
    return result;
}

double TextRenderer::measure_line(FontWeight weight, double px,
                                  const std::string& text,
                                  double tracking_em) const {
    const FontFace& f = face(weight);
    if (!f.valid) return 0.0;
    const float scale = scale_for(weight, px);
    double width = 0.0;
    int previous_cp = 0;
    size_t index = 0;
    while (index < text.size()) {
        uint32_t cp = 0;
        DecodeUtf8(text, index, cp);
        if (previous_cp != 0) {
            width += static_cast<double>(stbtt_GetCodepointKernAdvance(
                         &f.info, previous_cp, static_cast<int>(cp))) *
                     static_cast<double>(scale);
            width += tracking_em * px;
        }
        const Glyph& g = glyph(weight, px, cp);
        width += g.advance;
        previous_cp = static_cast<int>(cp);
    }
    return width;
}

std::vector<std::string> TextRenderer::split_lines(const std::string& text) const {
    const std::string clean = StripCarriageReturns(text);
    std::vector<std::string> lines;
    size_t start = 0;
    for (;;) {
        const size_t newline = clean.find('\n', start);
        if (newline == std::string::npos) {
            lines.push_back(clean.substr(start));
            break;
        }
        lines.push_back(clean.substr(start, newline - start));
        start = newline + 1;
    }
    return lines;
}

std::vector<std::string> TextRenderer::wrap_lines(FontWeight weight, double px,
                                                  const std::string& text,
                                                  double max_width) const {
    const std::string clean = StripCarriageReturns(text);
    std::vector<std::string> result;
    if (max_width <= 1.0) {
        result.push_back(clean);
        return result;
    }

    size_t paragraph_start = 0;
    for (;;) {
        const size_t newline = clean.find('\n', paragraph_start);
        const size_t paragraph_end =
            newline == std::string::npos ? clean.size() : newline;
        const std::string paragraph = clean.substr(paragraph_start,
                                                   paragraph_end - paragraph_start);
        if (paragraph.empty()) {
            result.push_back(std::string());
        } else {
            const size_t lines_before = result.size();
            size_t line_start = 0;
            size_t last_break = std::string::npos;
            size_t pos = 0;
            while (pos < paragraph.size()) {
                const size_t char_start = pos;
                pos = NextUtf8Index(paragraph, pos);
                const char ch = paragraph[char_start];
                if (ch == ' ') last_break = char_start;

                const std::string candidate = paragraph.substr(line_start, pos - line_start);
                if (measure_line(weight, px, candidate) > max_width &&
                    pos > line_start + 1) {
                    if (last_break != std::string::npos && last_break > line_start) {
                        std::string line = paragraph.substr(line_start,
                                                            last_break - line_start);
                        while (!line.empty() && line.back() == ' ') line.pop_back();
                        result.push_back(line);
                        line_start = last_break;
                        while (line_start < paragraph.size() &&
                               paragraph[line_start] == ' ') {
                            ++line_start;
                        }
                        last_break = std::string::npos;
                        pos = line_start;
                        continue;
                    }
                    // No usable break point: hard-break at the previous codepoint.
                    if (char_start > line_start) {
                        result.push_back(paragraph.substr(line_start,
                                                          char_start - line_start));
                        line_start = char_start;
                        last_break = std::string::npos;
                        pos = line_start;
                        continue;
                    }
                }
            }
            if (line_start < paragraph.size() || result.size() == lines_before) {
                std::string tail = paragraph.substr(line_start);
                while (!tail.empty() && tail.back() == ' ') tail.pop_back();
                result.push_back(tail);
            }
        }
        if (newline == std::string::npos) break;
        paragraph_start = newline + 1;
    }
    return result;
}

void TextRenderer::draw_text(cairo_t* cr, const TextStyle& style,
                             const std::string& text, double left, double top,
                             double right, double bottom, bool wrap) const {
    std::vector<std::string> lines;
    if (wrap) {
        lines = wrap_lines(style.weight, style.size, text, right - left);
    } else {
        lines = split_lines(text);
    }
    draw_lines(cr, style, lines, left, top, right, bottom, 0.0, false);
}

void TextRenderer::draw_lines(cairo_t* cr, const TextStyle& style,
                              const std::vector<std::string>& lines,
                              double left, double top, double right, double bottom,
                              double scroll, bool clip) const {
    if (!ok_ || lines.empty()) return;
    const FontWeight weight = style.weight;
    const FontFace& f = face(weight);
    if (!f.valid) return;

    const double px = style.size;
    const double lh = line_height(weight, px);
    const double asc = ascent(weight, px);
    const double block_height = lh * static_cast<double>(lines.size());
    double first_line_top = top - scroll;
    if (style.valign == VAlign::Middle) {
        first_line_top = top + (bottom - top - block_height) / 2.0;
    }

    cairo_save(cr);
    if (clip) {
        cairo_rectangle(cr, left, top, right - left, bottom - top);
        cairo_clip(cr);
    }
    SetColor(cr, style.rgb, style.alpha);
    const float scale = scale_for(weight, px);

    for (size_t li = 0; li < lines.size(); ++li) {
        const std::string& line = lines[li];
        const double line_top = first_line_top + static_cast<double>(li) * lh;
        const double line_bottom = line_top + lh;
        if (line_bottom < top - 4.0 || line_top > bottom + 4.0) {
            continue;
        }
        if (line.empty()) continue;
        const double width = measure_line(weight, px, line, style.tracking_em);
        double pen_x = left;
        if (style.align == HAlign::Center) {
            pen_x = left + (right - left - width) / 2.0;
        } else if (style.align == HAlign::Right) {
            pen_x = right - width;
        }
        const double baseline = line_top + asc;
        int previous_cp = 0;
        size_t index = 0;
        while (index < line.size()) {
            uint32_t cp = 0;
            DecodeUtf8(line, index, cp);
            if (previous_cp != 0) {
                pen_x += static_cast<double>(stbtt_GetCodepointKernAdvance(
                             &f.info, previous_cp, static_cast<int>(cp))) *
                         static_cast<double>(scale);
                pen_x += style.tracking_em * px;
            }
            const Glyph& g = glyph(weight, px, cp);
            if (g.surface && g.width > 0 && g.height > 0) {
                const double draw_x = std::floor(pen_x + 0.5) + g.xoff;
                const double draw_y = std::floor(baseline + 0.5) + g.yoff;
                cairo_mask_surface(cr, g.surface, draw_x, draw_y);
            }
            pen_x += g.advance;
            previous_cp = static_cast<int>(cp);
        }
    }
    cairo_restore(cr);
}

double TextRenderer::measure_wordmark(double px, double tracking_em) const {
    if (!ok_ || !faces_[static_cast<int>(FontWeight::Light)].valid ||
        !faces_[static_cast<int>(FontWeight::WordmarkLambda)].valid) {
        return 0.0;
    }
    const std::string prefix = "NIRQOB";
    const double prefix_width = measure_line(FontWeight::Light, px, prefix,
                                             tracking_em);
    const double lambda_width =
        glyph(FontWeight::WordmarkLambda, px, 0x039B).advance;
    return prefix_width + tracking_em * px + lambda_width;
}

void TextRenderer::draw_wordmark(cairo_t* cr, double px, uint32_t rgb, double cx,
                                 double baseline, double alpha,
                                 double tracking_em) const {
    if (!ok_ || !faces_[static_cast<int>(FontWeight::Light)].valid ||
        !faces_[static_cast<int>(FontWeight::WordmarkLambda)].valid) {
        return;
    }
    const std::string prefix = "NIRQOB";
    const double total = measure_wordmark(px, tracking_em);
    double pen_x = cx - total / 2.0;
    cairo_save(cr);
    SetColor(cr, rgb, alpha);

    const FontWeight latin_weight = FontWeight::Light;
    const FontFace& latin_face = face(latin_weight);
    const float latin_scale = scale_for(latin_weight, px);
    int previous_cp = 0;
    size_t index = 0;
    while (index < prefix.size()) {
        uint32_t cp = 0;
        DecodeUtf8(prefix, index, cp);
        if (previous_cp != 0) {
            pen_x += static_cast<double>(stbtt_GetCodepointKernAdvance(
                         &latin_face.info, previous_cp, static_cast<int>(cp))) *
                     static_cast<double>(latin_scale);
            pen_x += tracking_em * px;
        }
        const Glyph& g = glyph(latin_weight, px, cp);
        if (g.surface && g.width > 0 && g.height > 0) {
            const double draw_x = std::floor(pen_x + 0.5) + g.xoff;
            const double draw_y = std::floor(baseline + 0.5) + g.yoff;
            cairo_mask_surface(cr, g.surface, draw_x, draw_y);
        }
        pen_x += g.advance;
        previous_cp = static_cast<int>(cp);
    }

    pen_x += tracking_em * px;
    const Glyph& lambda = glyph(FontWeight::WordmarkLambda, px, 0x039B);
    if (lambda.surface && lambda.width > 0 && lambda.height > 0) {
        const double draw_x = std::floor(pen_x + 0.5) + lambda.xoff;
        const double draw_y = std::floor(baseline + 0.5) + lambda.yoff;
        cairo_mask_surface(cr, lambda.surface, draw_x, draw_y);
    }
    cairo_restore(cr);
}

}  // namespace nirqo::ui
