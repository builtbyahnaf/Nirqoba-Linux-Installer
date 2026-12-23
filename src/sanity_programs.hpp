// =============================================================================
// Nirqoba Linux Installer - Embedded sanity-check programs
// Generated/maintained from the feature sanity fixtures; each program is a
// self-contained .nrqba source compiled by the installed compiler.
// =============================================================================
#pragma once

constexpr const char* kSanityCoreLanguage = R"NRQ(import result;

interface Shape {
    int function area();
}

struct Rect {
    int w;
    int h;
}

impl Shape for Rect {
    int function area() {
        return self.w * self.h;
    }
}

class Counter {
    int value;

    int function bump(int delta) {
        self.value = self.value + delta;
        return self.value;
    }
}

struct Guard {
    int id;
}

impl Drop for Guard {
    void function drop() {
        print("guard_drop");
    }
}

enum Kind {
    Circle(int),
    Rect(int, int),
    Empty
}

fn() -> int function make_adder(int start) {
    var count = start;
    return fn () -> int {
        count = count + 1;
        return count;
    };
}

result.Result<int, int> function maybe_fail(int mode) {
    if (mode == 0) {
        return result.ok(11);
    }
    return result.err(99);
}

int function main() {
    var Counter c = Counter { value: 5 };
    if (c.bump(3) != 8) { return 1; }

    let Rect r = Rect { w: 4, h: 5 };
    let Shape s = r;
    if (s.area() != 20) { return 2; }

    let Kind k = Kind.Rect(3, 6);
    let int v = match k {
        Kind.Circle(radius) => radius,
        Kind.Rect(a, b) => a * b,
        Kind.Empty => 0
    };
    if (v != 18) { return 3; }

    let next = make_adder(10);
    gc.collect();
    if (next() != 11) { return 4; }
    gc.collect();
    if (next() != 12) { return 5; }

    var int[3] values = [1, 2, 3];
    if (values[0] + values[1] + values[2] != 6) { return 6; }

    {
        let Guard g = Guard { id: 7 };
        defer print("deferred");
    }

    var ptr int slot = memory.allocate<int>(1);
    slot[0] = 41;
    memory.deallocate(slot);

    var allocator = memory.arena_allocator(4096);
    var ptr int arena_slot = memory.allocate<int>(2, allocator);
    arena_slot[0] = 9;
    memory.deallocate(arena_slot);
    memory.destroy_allocator(allocator);

    let int attempts = attempt maybe_fail(1) fetch_error {
        error_type default: fallback 7;
    };
    if (attempts != 7) { return 7; }
    let int recovered = attempt maybe_fail(0) fetch_error {
        error_type default: fallback 7;
    };
    if (recovered != 11) { return 7; }

    print("SANITY:core-language:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityAsyncRuntime = R"NRQ(import hashmap;
import list;

async int function producer(Channel<int> ch) {
    let bool first = await channel.send(ch, 41);
    let bool second = await channel.send(ch, 42);
    channel.close(ch);
    return 1;
}

int function main() {
    var Channel<int> ch = channel.create<int>(2);
    defer channel.release(ch);
    var int response = 0;
    task_scope {
        Task<int> p = launch producer(ch);
        var int first = 0;
        var int second = 0;
        let bool got_first = await channel.receive(ch, &first);
        let bool got_second = await channel.receive(ch, &second);
        if (!got_first || !got_second || first != 41 || second != 42) { return 1; }
        response = await p;
    }
    if (response != 1) { return 2; }

    // Channel closed: another receive must report false rather than block.
    var Channel<int> empty = channel.create<int>(1);
    channel.close(empty);
    var int value = 0;
    if (await channel.receive(empty, &value)) { return 3; }

    gc.set_threshold(4096);
    gc.disable();
    gc.enable();
    gc.collect();
    let stats = gc.get_statistics();
    if (stats.collections == (0 as uint64)) { return 4; }

    var ptr hashmap.HashMap<string, int> ages =
        memory.allocate<hashmap.HashMap<string, int>>(
            sizeof(hashmap.HashMap<string, int>));
    (*ages).entries = memory.allocate<hashmap.MapEntry<string, int>>(
        sizeof(hashmap.MapEntry<string, int>) * 8);
    (*ages).capacity = 8;
    (*ages).count = 0;
    if (!hashmap.map_put<string, int>(ages, "ada", hashmap.hash_text("ada"), 36)) { return 5; }
    if (hashmap.map_get_or<string, int>(ages, "ada", hashmap.hash_text("ada"), -1) != 36) { return 6; }
    if (!hashmap.map_contains<string, int>(ages, "ada", hashmap.hash_text("ada"))) { return 7; }
    if (!hashmap.map_remove<string, int>(ages, "ada", hashmap.hash_text("ada"))) { return 8; }
    if (hashmap.map_len<string, int>(ages) != 0) { return 9; }

    var list.List<int> items = list.list_new<int>(4);
    var int i = 0;
    while (i < 4) {
        list.list_push<int>(&items, i + 1);
        i = i + 1;
    }
    if (list.list_len<int>(&items) != 4 || list.list_get<int>(&items, 3) != 4) { return 10; }

    print("SANITY:async-runtime:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityStdlibData = R"NRQ(import archive;
import compression;
import fs;
import glob;
import hash;
import json;
import list;
import path;
import random;
import result;
import string;
import tomlsupport;

list.List<uint8> function repeated_bytes(int count) {
    var list.List<uint8> out = list.list_new<uint8>(count);
    var int i = 0;
    while (i < count) {
        list.list_push<uint8>(&out, 65 as uint8);
        i = i + 1;
    }
    return out;
}

int function main() {
    if (string.to_upper("nirqoba") != "NIRQOBA") { return 1; }
    if (!string.starts_with("nirqoba", "nir")) { return 2; }
    if (string.replace("a-b", "-", "+") != "a+b") { return 3; }
    let result.Result<int64, int> parsed_int = string.parse_int("123");
    switch (parsed_int) {
        case Result.Ok(int64 value): { if (value != (123 as int64)) { return 4; } }
        case Result.Err(int code): { return 4; }
    }

    if (!glob.matches("src/*.nrqba", "src/app.nrqba")) { return 5; }
    if (glob.matches("*.txt", "app.nrqba")) { return 6; }
    if (path.basename("/opt/nirqoba/bin/nirqoba") != "nirqoba") { return 7; }
    if (path.extension("hello.nrqba") != "nrqba") { return 8; }

    let hash.HashDigest digest = hash.sha256_string("abc");
    if (!hash.digest_matches_hex(&digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) {
        return 9;
    }

    var list.List<uint8> original = repeated_bytes(200);
    let result.Result<list.List<uint8>, int> packed = compression.deflate(&original);
    switch (packed) {
        case Result.Ok(list.List<uint8> compressed_data): {
            var list.List<uint8> compressed = compressed_data;
            if (list.list_len<uint8>(&compressed) >= list.list_len<uint8>(&original)) { return 10; }
            let result.Result<list.List<uint8>, int> unpacked = compression.inflate(&compressed);
            switch (unpacked) {
                case Result.Ok(list.List<uint8> decoded_data): {
                    var list.List<uint8> decoded = decoded_data;
                    if (list.list_len<uint8>(&decoded) != 200) { return 11; }
                    if (list.list_get<uint8>(&decoded, 0) != (65 as uint8)) { return 12; }
                }
                case Result.Err(int code): { return 13; }
            }
        }
        case Result.Err(int code): { return 14; }
    }

    let result.Result<json.JsonDocument, json.JsonError> parsed_json =
        json.parse("{\"number\":42,\"text\":\"ok\",\"flag\":true}");
    switch (parsed_json) {
        case Result.Ok(json.JsonDocument document): {
            var json.JsonDocument doc = document;
            let int32 root = doc.root();
            if (doc.as_int(doc.get(root, "number")) != (42 as int64)) { return 15; }
            if (doc.as_string(doc.get(root, "text")) != "ok") { return 16; }
            if (!doc.as_bool(doc.get(root, "flag"))) { return 17; }
            let string_owned serialized = json.stringify(&doc);
            if (serialized.length < 10) { return 18; }
        }
        case Result.Err(json.JsonError error): { return 19; }
    }

    let result.Result<tomlsupport.TomlDocument, tomlsupport.TomlError> parsed_toml =
        tomlsupport.parse("number = 42\ntext = \"ok\"\n");
    switch (parsed_toml) {
        case Result.Ok(tomlsupport.TomlDocument document): {
            var tomlsupport.TomlDocument doc = document;
            let int32 root = doc.root();
            if (doc.as_integer(doc.get(root, "number")) != (42 as int64)) { return 20; }
            if (doc.as_string(doc.get(root, "text")) != "ok") { return 21; }
            let string_owned serialized = tomlsupport.stringify(&doc);
            if (serialized.length < 5) { return 22; }
        }
        case Result.Err(tomlsupport.TomlError error): { return 23; }
    }

    var random.Rng first = random.Rng.from_seed(123456 as uint64);
    var random.Rng second = random.Rng.from_seed(123456 as uint64);
    if (first.next_u64() != second.next_u64()) { return 24; }

    var list.List<uint8> payload = repeated_bytes(16);
    var archive.ArchiveWriter zip = archive.ArchiveWriter.create_zip();
    let result.Result<bool, int> added = zip.add_file("hello.txt", &payload);
    switch (added) {
        case Result.Ok(bool ok): { if (!ok) { return 25; } }
        case Result.Err(int code): { return 26; }
    }
    let result.Result<list.List<uint8>, int> archive_bytes = zip.to_bytes();
    switch (archive_bytes) {
        case Result.Ok(list.List<uint8> archive_data): {
            var list.List<uint8> data = archive_data;
            let result.Result<archive.ArchiveReader, int> opened = archive.open_archive_bytes(&data);
            switch (opened) {
                case Result.Ok(archive.ArchiveReader reader): {
                    var archive.ArchiveReader view = reader;
                    if (view.entry_count() != 1) { return 27; }
                    if (!view.contains("hello.txt")) { return 28; }
                }
                case Result.Err(int code): { return 29; }
            }
        }
        case Result.Err(int code): { return 30; }
    }

    let result.Result<bool, int> wrote = fs.write_text("sanity_data.txt", "nirqoba-stdlib-data");
    switch (wrote) {
        case Result.Ok(bool ok): { if (!ok) { return 31; } }
        case Result.Err(int code): { return 32; }
    }
    let result.Result<string_owned, int> read_back = fs.read_text("sanity_data.txt");
    switch (read_back) {
        case Result.Ok(string_owned text): {
            if (text != "nirqoba-stdlib-data") { return 33; }
        }
        case Result.Err(int code): { return 34; }
    }
    fs.remove_file("sanity_data.txt");

    print("SANITY:stdlib-data:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityStdlibOs = R"NRQ(import env;
import file;
import fs;
import io;
import list;
import process;
import result;
import string;
import time;

int function main() {
    if (!io.write_stdout("") || !io.write_stderr("")) { return 1; }

    let result.Result<bool, int> set_env = env.set("NRQ_SANITY_ENV", "ok");
    switch (set_env) {
        case Result.Ok(bool ok): { if (!ok) { return 2; } }
        case Result.Err(int code): { return 3; }
    }
    let result.Result<string_owned, int> got_env = env.var("NRQ_SANITY_ENV");
    switch (got_env) {
        case Result.Ok(string_owned value): { if (value != "ok") { return 4; } }
        case Result.Err(int code): { return 5; }
    }
    let result.Result<bool, int> removed_env = env.remove("NRQ_SANITY_ENV");
    switch (removed_env) {
        case Result.Ok(bool ok): { if (!ok) { return 6; } }
        case Result.Err(int code): { return 7; }
    }

    if (time.now_unix_sec() <= (0 as int64)) { return 8; }
    if (time.monotonic_us() < (0 as int64)) { return 9; }

    let result.Result<bool, int> wrote = fs.write_text("sanity_os.txt", "os-ok");
    switch (wrote) {
        case Result.Ok(bool ok): { if (!ok) { return 10; } }
        case Result.Err(int code): { return 11; }
    }
    let string borrowed = file.read_text("sanity_os.txt");
    if (borrowed != "os-ok") { return 12; }
    let result.Result<bool, int> removed = file.remove("sanity_os.txt");
    switch (removed) {
        case Result.Ok(bool ok): { if (!ok) { return 13; } }
        case Result.Err(int code): { return 14; }
    }

    let result.Result<process.Command, int> made = process.Command.new("/bin/sh");
    switch (made) {
        case Result.Ok(process.Command command): {
            let result.Result<bool, int> arg1 = command.arg("-c");
            switch (arg1) {
                case Result.Ok(bool ok): {
                    if (!ok) { return 16; }
                }
                case Result.Err(int code): { return 17; }
            }
            let result.Result<bool, int> arg2 = command.arg("printf child-ok");
            switch (arg2) {
                case Result.Ok(bool ok): {
                    if (!ok) { return 18; }
                }
                case Result.Err(int code): { return 19; }
            }
            let result.Result<process.Output, process.SpawnError> ran = command.run();
            switch (ran) {
                case Result.Ok(process.Output output): {
                    if (output.exit_code != 0) { return 20; }
                    if (output.stdout != "child-ok") { return 21; }
                }
                case Result.Err(process.SpawnError error): { return 22; }
            }
        }
        case Result.Err(int code): { return 23; }
    }

    print("SANITY:stdlib-os:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityFfi = R"NRQ(@repr(C)
struct Sample {
    int32 number;
    float scale;
}

extern "C" float function nrq_ffi_sample_scale(Sample sample);
extern "C" int32 function printf(ptr byte format, ...);
extern "C" uint64 function strlen(ptr byte text);

int function main() {
    var Sample sample = Sample { number: 6 as int32, scale: 1.5 as float };
    let float result = nrq_ffi_sample_scale(sample);
    if ((result as double) < 8.9 || (result as double) > 9.1) { return 1; }
    if (strlen("nirqoba") != (7 as uint64)) { return 2; }
    printf("SANITY:ffi:%s\n", "OK");
    return 0;
}
)NRQ";

constexpr const char* kSanitySqlite = R"NRQ(import result;
import sqlite;

int function main() {
    let result.Result<sqlite.Database, sqlite.SqliteError> opened =
        sqlite.Database.open_memory();
    switch (opened) {
        case Result.Ok(sqlite.Database database): {
            var sqlite.Database db = database;
            db.exec("CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT, value INTEGER);");
            db.exec("INSERT INTO items(name, value) VALUES('alpha', 42);");
            db.exec("INSERT INTO items(name, value) VALUES('beta', 7);");

            let result.Result<sqlite.Statement, sqlite.SqliteError> prepared =
                db.prepare("SELECT count(*), sum(value) FROM items WHERE name = ?1;");
            switch (prepared) {
                case Result.Ok(sqlite.Statement statement): {
                    var sqlite.Statement query = statement;
                    query.bind_text(1 as int32, "alpha");
                    let result.Result<bool, sqlite.SqliteError> stepped = query.step();
                    switch (stepped) {
                        case Result.Ok(bool has_row): {
                            if (!has_row) { return 1; }
                            if (query.col_int(0 as int32) != (1 as int32)) { return 2; }
                            if (query.col_int(1 as int32) != (42 as int32)) { return 3; }
                        }
                        case Result.Err(sqlite.SqliteError error): { return 4; }
                    }
                }
                case Result.Err(sqlite.SqliteError error): { return 5; }
            }

            db.exec("CREATE VIRTUAL TABLE notes USING fts5(content);");
            db.exec("INSERT INTO notes(content) VALUES('nirqoba sqlite check');");
            let result.Result<sqlite.Statement, sqlite.SqliteError> fts =
                db.prepare("SELECT json_extract('{\"n\":9}', '$.n'), count(*) FROM notes WHERE notes MATCH 'sqlite';");
            switch (fts) {
                case Result.Ok(sqlite.Statement statement): {
                    var sqlite.Statement query = statement;
                    let result.Result<bool, sqlite.SqliteError> stepped = query.step();
                    switch (stepped) {
                        case Result.Ok(bool has_row): {
                            if (!has_row) { return 6; }
                            if (query.col_int(0 as int32) != (9 as int32)) { return 7; }
                            if (query.col_int(1 as int32) != (1 as int32)) { return 8; }
                        }
                        case Result.Err(sqlite.SqliteError error): { return 9; }
                    }
                }
                case Result.Err(sqlite.SqliteError error): { return 10; }
            }
        }
        case Result.Err(sqlite.SqliteError error): { return 11; }
    }
    print("SANITY:sqlite:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityImage = R"NRQ(import image;
import list;
import result;

int function main() {
    var list.List<uint8> png = list.list_new<uint8>(71);
    let int[71] bytes = [
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 2, 0, 0, 0, 1, 8, 6, 0, 0, 0, 244, 34, 127, 138,
        0, 0, 0, 14, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 66,
        255, 1, 15, 249, 3, 253, 133, 17, 153, 118, 0, 0, 0, 0, 73, 69,
        78, 68, 174, 66, 96, 130
    ];
    var int i = 0;
    while (i < 71) {
        list.list_push<uint8>(&png, bytes[i] as uint8);
        i = i + 1;
    }

    let result.Result<image.Image, string_owned> decoded = image.Image.load_bytes(&png);
    switch (decoded) {
        case Result.Ok(image.Image loaded): {
            var image.Image img = loaded;
            if (img.width() != (2 as int32) || img.height() != (1 as int32)) { return 1; }
            if (img.channels() != (4 as int32)) { return 2; }
            if (img.get_pixel_rgba(0 as int32, 0 as int32) != (0xFF0000FF as uint32)) { return 3; }
            if (img.get_pixel_rgba(1 as int32, 0 as int32) != (0x0000FFFF as uint32)) { return 4; }
        }
        case Result.Err(string_owned error): { return 5; }
    }
    print("SANITY:image:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityAudio = R"NRQ(import audio;
import fs;
import list;
import math;
import result;

void function push_u16(borrow mut ptr list.List<uint8> buf, uint32 value) {
    list.list_push<uint8>(buf, (value & (255 as uint32)) as uint8);
    list.list_push<uint8>(buf, ((value >> (8 as uint32)) & (255 as uint32)) as uint8);
}

void function push_u32(borrow mut ptr list.List<uint8> buf, uint32 value) {
    list.list_push<uint8>(buf, (value & (255 as uint32)) as uint8);
    list.list_push<uint8>(buf, ((value >> (8 as uint32)) & (255 as uint32)) as uint8);
    list.list_push<uint8>(buf, ((value >> (16 as uint32)) & (255 as uint32)) as uint8);
    list.list_push<uint8>(buf, ((value >> (24 as uint32)) & (255 as uint32)) as uint8);
}

void function write_tone(string path, int frames) {
    let uint32 data_bytes = (frames * 2) as uint32;
    var list.List<uint8> wav = list.list_new<uint8>(44 + frames * 2);
    list.list_push<uint8>(&wav, 82 as uint8);
    list.list_push<uint8>(&wav, 73 as uint8);
    list.list_push<uint8>(&wav, 70 as uint8);
    list.list_push<uint8>(&wav, 70 as uint8);
    push_u32(&wav, (36 as uint32) + data_bytes);
    list.list_push<uint8>(&wav, 87 as uint8);
    list.list_push<uint8>(&wav, 65 as uint8);
    list.list_push<uint8>(&wav, 86 as uint8);
    list.list_push<uint8>(&wav, 69 as uint8);
    list.list_push<uint8>(&wav, 102 as uint8);
    list.list_push<uint8>(&wav, 109 as uint8);
    list.list_push<uint8>(&wav, 116 as uint8);
    list.list_push<uint8>(&wav, 32 as uint8);
    push_u32(&wav, 16 as uint32);
    push_u16(&wav, 1 as uint32);
    push_u16(&wav, 1 as uint32);
    push_u32(&wav, 44100 as uint32);
    push_u32(&wav, 88200 as uint32);
    push_u16(&wav, 2 as uint32);
    push_u16(&wav, 16 as uint32);
    list.list_push<uint8>(&wav, 100 as uint8);
    list.list_push<uint8>(&wav, 97 as uint8);
    list.list_push<uint8>(&wav, 116 as uint8);
    list.list_push<uint8>(&wav, 97 as uint8);
    push_u32(&wav, data_bytes);

    var int i = 0;
    while (i < frames) {
        let double phase = math.TAU * 440.0 * (i as double) / 44100.0;
        let int sample = (math.sin(phase) * 16000.0) as int;
        push_u16(&wav, (sample & 65535) as uint32);
        i = i + 1;
    }
    fs.write_bytes(path, &wav);
}

int function main() {
    let string wav_path = "sanity_tone.wav";
    write_tone(wav_path, 2048);

    let result.Result<audio.AudioEngine, string_owned> created =
        audio.AudioEngine.create_headless(44100 as uint32, 2 as uint32);
    switch (created) {
        case Result.Ok(audio.AudioEngine engine_value): {
            var audio.AudioEngine engine = engine_value;
            if (engine.channels() != (2 as uint32)) { return 1; }
            let result.Result<audio.Sound, string_owned> loaded = engine.load_sound(wav_path);
            switch (loaded) {
                case Result.Ok(audio.Sound sound_value): {
                    var audio.Sound sound = sound_value;
                    sound.set_volume(0.5 as float);
                    sound.set_pan(0.0 as float);
                    sound.set_looping(true);
                    if (!sound.play()) { return 2; }
                    if (!sound.is_playing()) { return 3; }
                    var list.List<float> pcm = engine.read_pcm_frames(256 as uint32);
                    if (list.list_len<float>(&pcm) != 512) { return 4; }
                    var double energy = 0.0;
                    var int i = 0;
                    while (i < 512) {
                        let double sample = list.list_get<float>(&pcm, i) as double;
                        if (sample < 0.0) { energy = energy + (0.0 - sample); }
                        else { energy = energy + sample; }
                        i = i + 1;
                    }
                    if (energy <= 0.1) { return 5; }
                    sound.stop();
                    if (sound.is_playing()) { return 6; }
                }
                case Result.Err(string_owned error): { return 7; }
            }
        }
        case Result.Err(string_owned error): { return 8; }
    }
    fs.remove_file(wav_path);
    print("SANITY:audio:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityFont = R"NRQ(import font;
import list;
import result;

int function main(string[] args) {
    if (args.length < 1) { return 1; }
    let result.Result<font.Font, string_owned> loaded = font.Font.load_file(args[0]);
    switch (loaded) {
        case Result.Ok(font.Font font_value): {
            var font.Font face = font_value;
            let font.FontMetrics metrics = face.line_metrics(24.0 as float);
            if (metrics.ascent <= (0.0 as float)) { return 2; }
            if (metrics.line_height <= (0.0 as float)) { return 3; }
            let font.TextMetrics measured = face.measure_text("Nirqoba", 24.0 as float);
            if (measured.width <= (20.0 as float)) { return 4; }
            var font.GlyphBitmap glyph = face.rasterize_glyph(65 as int32, 32.0 as float);
            if (glyph.width <= (0 as int32) || glyph.height <= (0 as int32)) { return 5; }
            var int covered = 0;
            var int i = 0;
            while (i < list.list_len<uint8>(&glyph.alpha)) {
                if (list.list_get<uint8>(&glyph.alpha, i) > (0 as uint8)) {
                    covered = covered + 1;
                }
                i = i + 1;
            }
            if (covered <= 10) { return 6; }
            var font.TextBitmap bitmap = face.render_text_rgba(
                "OK", 20.0 as float, 255 as uint8, 255 as uint8, 255 as uint8, 255 as uint8);
            if (bitmap.width <= (5 as int32)) { return 7; }
        }
        case Result.Err(string_owned error): { return 8; }
    }
    print("SANITY:font:OK");
    return 0;
}
)NRQ";

constexpr const char* kSanityDebugRuntime = R"NRQ(int function main() {
    var ptr int values = memory.allocate<int>(4);
    values[0] = 7;
    values[1] = 11;
    gc.collect();
    let stats = gc.get_statistics();
    if (values[0] + values[1] != 18) { return 1; }
    if (stats.collections < (0 as uint64)) { return 2; }
    memory.deallocate(values);
    print("SANITY:debug-runtime:OK");
    return 0;
}
)NRQ";
