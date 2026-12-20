// runtime/src/string_linux.cpp
// Linux implementation of the text operations behind `string` and
// `string_owned`.
//
// The CRT's formatting and parsing do the numeric work: this file is the
// boundary between them and the language's ownership rules, so every buffer it
// creates comes from the same counted allocator as `file.read_text_owned` and is
// released by the same `nrq_file_text_release` the compiler installs as a
// `string_owned` value's destructor.

#include "nirqoba/runtime/string_ops.h"

#include "nirqoba/runtime/file.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// A string operand may be null (an uninitialized or failed producer), and the
// language's own empty string is a valid value, so null is read as empty rather
// than rejected: every operation here is total.
const char* or_empty(const char* text) {
    return text ? text : "";
}

size_t byte_length(const char* text) {
    return text ? std::strlen(text) : 0;
}

// Copies `chars` bytes into freshly owned text. The call is the single place a
// string operation touches the allocator, so every producer reports its buffer
// the same way to the live-text counter.
char* own_copy(const char* source, size_t chars) {
    char* buffer = nrq_owned_text_allocate(static_cast<int64_t>(chars) + 1);
    if (!buffer) return nullptr;
    if (chars != 0) std::memcpy(buffer, source, chars);
    buffer[chars] = '\0';
    return buffer;
}

}  // namespace

int64_t nrq_string_length(const char* text) {
    return static_cast<int64_t>(byte_length(text));
}

int32_t nrq_string_equals(const char* left, const char* right) {
    return std::strcmp(or_empty(left), or_empty(right)) == 0 ? 1 : 0;
}

char* nrq_string_concat(const char* left, const char* right) {
    const char* first = or_empty(left);
    const char* second = or_empty(right);
    const size_t first_length = std::strlen(first);
    const size_t second_length = std::strlen(second);
    char* buffer = nrq_owned_text_allocate(
        static_cast<int64_t>(first_length + second_length) + 1);
    if (!buffer) return nullptr;
    if (first_length != 0) std::memcpy(buffer, first, first_length);
    if (second_length != 0)
        std::memcpy(buffer + first_length, second, second_length);
    buffer[first_length + second_length] = '\0';
    return buffer;
}

int32_t nrq_string_byte_at(const char* text, int64_t index) {
    const char* source = or_empty(text);
    if (index < 0) return 0;
    const int64_t length = static_cast<int64_t>(std::strlen(source));
    if (index >= length) return 0;
    return static_cast<int32_t>(static_cast<unsigned char>(source[index]));
}

char* nrq_string_slice(const char* text, int64_t start, int64_t end) {
    const char* source = or_empty(text);
    const int64_t length = static_cast<int64_t>(std::strlen(source));
    if (start < 0) start = 0;
    if (start > length) start = length;
    if (end < start) end = start;
    if (end > length) end = length;
    return own_copy(source + start, static_cast<size_t>(end - start));
}

char* nrq_string_from_int(int64_t value) {
    char digits[32];
    const int written = std::snprintf(digits, sizeof(digits), "%lld",
                                      static_cast<long long>(value));
    if (written < 0) return own_copy("", 0);
    const size_t chars = static_cast<size_t>(written) < sizeof(digits)
                             ? static_cast<size_t>(written)
                             : sizeof(digits) - 1;
    return own_copy(digits, chars);
}

char* nrq_string_from_float(double value) {
    // `%g` drops trailing zeros, which is what makes 2.5 print as "2.5" rather
    // than "2.500000", and the 15 significant digits keep a round trip through
    // nrq_string_to_float exact for ordinary values.
    char digits[64];
    int written = std::snprintf(digits, sizeof(digits), "%.15g", value);
    if (written < 0) return own_copy("", 0);
    if (static_cast<size_t>(written) >= sizeof(digits)) {
        written = std::snprintf(digits, sizeof(digits), "%g", value);
        if (written < 0) return own_copy("", 0);
    }
    const size_t chars = static_cast<size_t>(written) < sizeof(digits)
                             ? static_cast<size_t>(written)
                             : sizeof(digits) - 1;
    return own_copy(digits, chars);
}

int64_t nrq_string_to_int(const char* text) {
    const char* source = or_empty(text);
    char* end = nullptr;
    const long long value = std::strtoll(source, &end, 10);
    if (end == source) return 0;
    return static_cast<int64_t>(value);
}

double nrq_string_to_float(const char* text) {
    const char* source = or_empty(text);
    char* end = nullptr;
    const double value = std::strtod(source, &end);
    if (end == source) return 0.0;
    return value;
}

// `find` is the single search the language exposes: `contains` and the byte-index
// answer are the same walk, so an empty needle lands at byte 0 in both.
int64_t nrq_string_find(const char* text, const char* needle) {
    const char* source = or_empty(text);
    const char* found = std::strstr(source, or_empty(needle));
    if (!found) return -1;
    return static_cast<int64_t>(found - source);
}

int32_t nrq_string_contains(const char* text, const char* needle) {
    return nrq_string_find(text, needle) >= 0 ? 1 : 0;
}

char* nrq_string_trim(const char* text) {
    const char* source = or_empty(text);
    const auto is_space = [](unsigned char byte) {
        return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r' ||
               byte == '\f' || byte == '\v';
    };
    size_t begin = 0;
    size_t end = std::strlen(source);
    while (begin < end && is_space(static_cast<unsigned char>(source[begin]))) ++begin;
    while (end > begin && is_space(static_cast<unsigned char>(source[end - 1]))) --end;
    return own_copy(source + begin, end - begin);
}

// A builder owns its working buffer, length and capacity. Those bytes are plain
// CRT memory, not counted text: only what `build` copies out becomes a
// language-owned string, so a builder the program drops early releases nothing
// the language can still observe.
struct TextBuilder {
    char* data;
    size_t length;
    size_t capacity;
};

namespace {

void builder_reserve(TextBuilder* builder, size_t extra) {
    if (builder->length + extra + 1 <= builder->capacity) return;
    size_t wanted = builder->capacity == 0 ? 64 : builder->capacity;
    while (wanted < builder->length + extra + 1) wanted *= 2;
    char* grown = static_cast<char*>(std::realloc(builder->data, wanted));
    if (!grown) return;  // Out of memory: keep the bytes already accumulated.
    builder->data = grown;
    builder->capacity = wanted;
}

}  // namespace

void* nrq_string_builder_new(void) {
    auto* builder = static_cast<TextBuilder*>(std::calloc(1, sizeof(TextBuilder)));
    if (!builder) return nullptr;
    builder_reserve(builder, 0);
    if (!builder->data) {
        std::free(builder);
        return nullptr;
    }
    builder->data[0] = '\0';
    return builder;
}

void nrq_string_builder_append(void* handle, const char* text) {
    auto* builder = static_cast<TextBuilder*>(handle);
    if (!builder || !text) return;
    const size_t chars = std::strlen(text);
    if (chars == 0) return;
    builder_reserve(builder, chars);
    if (builder->length + chars + 1 > builder->capacity) return;
    std::memcpy(builder->data + builder->length, text, chars);
    builder->length += chars;
    builder->data[builder->length] = '\0';
}

char* nrq_string_builder_build(void* handle) {
    auto* builder = static_cast<TextBuilder*>(handle);
    if (!builder || !builder->data) return own_copy("", 0);
    return own_copy(builder->data, builder->length);
}

void nrq_string_builder_free(void* handle) {
    auto* builder = static_cast<TextBuilder*>(handle);
    if (!builder) return;
    std::free(builder->data);
    std::free(builder);
}

int32_t nrq_string_starts_with(const char* text, const char* affix) {
    const char* head = or_empty(affix);
    const size_t head_length = std::strlen(head);
    return std::strncmp(or_empty(text), head, head_length) == 0 ? 1 : 0;
}

int32_t nrq_string_ends_with(const char* text, const char* affix) {
    const char* source = or_empty(text);
    const char* tail = or_empty(affix);
    const size_t source_length = std::strlen(source);
    const size_t tail_length = std::strlen(tail);
    if (tail_length > source_length) return 0;
    return std::memcmp(source + source_length - tail_length, tail,
                       tail_length) == 0
               ? 1
               : 0;
}

char* nrq_string_to_lower(const char* text) {
    const char* source = or_empty(text);
    const size_t length = std::strlen(source);
    char* copy = own_copy(source, length);
    if (!copy) return nullptr;
    for (size_t index = 0; index < length; ++index) {
        const unsigned char byte = static_cast<unsigned char>(copy[index]);
        if (byte >= 'A' && byte <= 'Z')
            copy[index] = static_cast<char>(byte + ('a' - 'A'));
    }
    return copy;
}

char* nrq_string_to_upper(const char* text) {
    const char* source = or_empty(text);
    const size_t length = std::strlen(source);
    char* copy = own_copy(source, length);
    if (!copy) return nullptr;
    for (size_t index = 0; index < length; ++index) {
        const unsigned char byte = static_cast<unsigned char>(copy[index]);
        if (byte >= 'a' && byte <= 'z')
            copy[index] = static_cast<char>(byte - ('a' - 'A'));
    }
    return copy;
}

char* nrq_string_replace(const char* text, const char* needle,
                         const char* replacement) {
    const char* source = or_empty(text);
    const char* target = or_empty(needle);
    const char* insert = or_empty(replacement);
    const size_t source_length = std::strlen(source);
    const size_t needle_length = std::strlen(target);
    // An empty needle occurs between every two bytes; replacing each occurrence
    // has no finite answer, so the empty needle leaves the text alone.
    if (needle_length == 0) return own_copy(source, source_length);

    const size_t insert_length = std::strlen(insert);
    int64_t occurrences = 0;
    const char* scan = source;
    while ((scan = std::strstr(scan, target)) != nullptr) {
        ++occurrences;
        scan += needle_length;
    }
    const int64_t result_length = static_cast<int64_t>(source_length) +
                                  occurrences * (static_cast<int64_t>(insert_length) -
                                                 static_cast<int64_t>(needle_length));
    char* buffer = nrq_owned_text_allocate(result_length + 1);
    if (!buffer) return nullptr;

    const char* cursor = source;
    char* out = buffer;
    while (occurrences > 0) {
        const char* found = std::strstr(cursor, target);
        const size_t run = static_cast<size_t>(found - cursor);
        if (run != 0) {
            std::memcpy(out, cursor, run);
            out += run;
        }
        if (insert_length != 0) {
            std::memcpy(out, insert, insert_length);
            out += insert_length;
        }
        cursor = found + needle_length;
        --occurrences;
    }
    const size_t tail = std::strlen(cursor);
    if (tail != 0) std::memcpy(out, cursor, tail);
    out += tail;
    *out = '\0';
    return buffer;
}

int64_t nrq_string_split_count(const char* text, const char* delimiter) {
    const char* source = or_empty(text);
    const char* separator = or_empty(delimiter);
    const size_t separator_length = std::strlen(separator);
    // An empty delimiter cannot partition a string, so the text is one part.
    if (separator_length == 0) return 1;
    int64_t count = 1;
    const char* scan = source;
    while ((scan = std::strstr(scan, separator)) != nullptr) {
        ++count;
        scan += separator_length;
    }
    return count;
}

char* nrq_string_split_at(const char* text, const char* delimiter,
                          int64_t index) {
    if (index < 0) return own_copy("", 0);
    const char* source = or_empty(text);
    const char* separator = or_empty(delimiter);
    const size_t separator_length = std::strlen(separator);
    if (separator_length == 0) {
        if (index != 0) return own_copy("", 0);
        return own_copy(source, std::strlen(source));
    }
    const char* part = source;
    int64_t current = 0;
    while (current < index) {
        const char* found = std::strstr(part, separator);
        if (!found) return own_copy("", 0);
        part = found + separator_length;
        ++current;
    }
    const char* end = std::strstr(part, separator);
    const size_t part_length =
        end ? static_cast<size_t>(end - part) : std::strlen(part);
    return own_copy(part, part_length);
}

namespace {

// The number of bytes in the UTF-8 sequence `lead` begins: 1 for an ASCII byte
// or a stray continuation/invalid lead, 2, 3 or 4 for a well-formed one. A
// continuation byte is not a lead, so it yields one replacement character.
int64_t utf8_sequence_length(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xe0) == 0xc0) return 2;
    if ((lead & 0xf0) == 0xe0) return 3;
    if ((lead & 0xf8) == 0xf0) return 4;
    return 1;
}

bool continuation(unsigned char byte) { return (byte & 0xc0) == 0x80; }

// Decodes the sequence at `source`, returning its scalar value and the number of
// bytes consumed. A byte that does not begin a well-formed sequence is one
// U+FFFD, and a truncated or overlong sequence is one U+FFFD too, so a byte
// never belongs to two answers and iteration always advances.
int32_t decode_code_point(const char* source, int64_t& consumed) {
    const unsigned char lead = static_cast<unsigned char>(source[0]);
    const int64_t width = utf8_sequence_length(lead);
    if (width == 1) {
        consumed = 1;
        return lead < 0x80 ? static_cast<int32_t>(lead) : 0xfffd;
    }
    if (width == 2) {
        const unsigned char second = static_cast<unsigned char>(source[1]);
        if (second == 0 || !continuation(second)) {
            consumed = 1;
            return 0xfffd;
        }
        consumed = 2;
        const int32_t value = ((lead & 0x1f) << 6) | (second & 0x3f);
        return value < 0x80 ? 0xfffd : value;
    }
    if (width == 3) {
        const unsigned char second = static_cast<unsigned char>(source[1]);
        if (second == 0 || !continuation(second)) {
            consumed = 1;
            return 0xfffd;
        }
        const unsigned char third = static_cast<unsigned char>(source[2]);
        if (third == 0 || !continuation(third)) {
            consumed = 1;
            return 0xfffd;
        }
        consumed = 3;
        const int32_t value = ((lead & 0x0f) << 12) |
                              ((second & 0x3f) << 6) | (third & 0x3f);
        if (value < 0x800 || (value >= 0xd800 && value <= 0xdfff))
            return 0xfffd;
        return value;
    }
    // Check each continuation byte before reading the next one: a truncated
    // sequence ends at a NUL, and reading past it would be a heap over-read.
    const unsigned char second = static_cast<unsigned char>(source[1]);
    if (second == 0 || !continuation(second)) {
        consumed = 1;
        return 0xfffd;
    }
    const unsigned char third = static_cast<unsigned char>(source[2]);
    if (third == 0 || !continuation(third)) {
        consumed = 1;
        return 0xfffd;
    }
    const unsigned char fourth = static_cast<unsigned char>(source[3]);
    if (fourth == 0 || !continuation(fourth)) {
        consumed = 1;
        return 0xfffd;
    }
    consumed = 4;
    const int32_t value = ((lead & 0x07) << 18) | ((second & 0x3f) << 12) |
                          ((third & 0x3f) << 6) | (fourth & 0x3f);
    if (value < 0x10000 || value > 0x10ffff) return 0xfffd;
    return value;
}

}  // namespace

int64_t nrq_string_code_point_count(const char* text) {
    const char* cursor = or_empty(text);
    int64_t count = 0;
    while (*cursor != '\0') {
        int64_t consumed = 1;
        decode_code_point(cursor, consumed);
        cursor += consumed;
        ++count;
    }
    return count;
}

int32_t nrq_string_code_point_at(const char* text, int64_t index) {
    if (index < 0) return 0xfffd;
    const char* cursor = or_empty(text);
    int64_t current = 0;
    while (*cursor != '\0') {
        int64_t consumed = 1;
        const int32_t value = decode_code_point(cursor, consumed);
        if (current == index) return value;
        cursor += consumed;
        ++current;
    }
    return 0xfffd;
}

namespace {
struct StringListHeader {
    char* const* items;
    int64_t len;
    int64_t cap;
};
}  // namespace

const char* nrq_string_list_element(const void* list, int64_t index) {
    if (list == nullptr || index < 0) return "";
    const auto* header = static_cast<const StringListHeader*>(list);
    if (index >= header->len) return "";
    const char* element = header->items[index];
    return element ? element : "";
}

char* nrq_string_join_list(const void* list, const char* separator) {
    if (list == nullptr) return own_copy("", 0);
    const auto* header = static_cast<const StringListHeader*>(list);
    const char* between = or_empty(separator);
    const size_t between_length = std::strlen(between);
    int64_t total = 0;
    int64_t index = 0;
    while (index < header->len) {
        const char* element = header->items[index];
        total += element ? static_cast<int64_t>(std::strlen(element)) : 0;
        if (index + 1 < header->len)
            total += static_cast<int64_t>(between_length);
        ++index;
    }
    char* buffer = nrq_owned_text_allocate(total + 1);
    if (!buffer) return nullptr;
    char* out = buffer;
    index = 0;
    while (index < header->len) {
        const char* element = header->items[index];
        if (element) {
            const size_t length = std::strlen(element);
            if (length != 0) {
                std::memcpy(out, element, length);
                out += length;
            }
        }
        if (index + 1 < header->len && between_length != 0) {
            std::memcpy(out, between, between_length);
            out += between_length;
        }
        ++index;
    }
    *out = '\0';
    return buffer;
}
