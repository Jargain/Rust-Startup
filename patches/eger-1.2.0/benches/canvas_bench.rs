//! Benchmarks for `eger::canvas`: full frame rendering vs. incremental
//! (damage-tracked) rendering vs. patch-only presentation, plus the
//! cell-space string diff used by video playback.
//!
//! The interesting comparisons:
//!
//! - `full_render_to_string` — the cost of a whole-frame render.
//! - `incremental_*` — the same frame with damage tracking, where cost is
//!   proportional to what moved rather than to canvas size.
//! - `present_*` — bytes emitted to the terminal for a frame (patch-only).
//! - `diff_frame_*` — video playback's per-frame patch cost, Line vs Cell.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use eger::canvas::Canvas;
use eger::{DiffGranularity, Rgb};

/// (80x24) classic terminal, (240x80) large, (480x135) a 4K pixel display
/// at a typical 8x16 cell size — the "4K terminal" stress case.
const SIZES: [(u32, u32); 3] = [(80, 24), (240, 80), (480, 135)];

/// Paints a busy frame: a colored gradient field plus text, i.e. many color
/// runs (the worst case for escape emission).
fn paint(c: &mut Canvas, w: u32, h: u32) {
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let r = (x * 255 / w.max(1) as i32) as u8;
            let g = (y * 255 / h.max(1) as i32) as u8;
            let ch = if (x + y) % 2 == 0 { '#' } else { '+' };
            c.put(x, y, ch, Some(Rgb::new(r, g, 128)));
        }
    }
    c.text(1, 1, "EGER canvas benchmark", Some(Rgb::WHITE));
}

fn painted_canvas(w: u32, h: u32) -> Canvas {
    let mut c = Canvas::new(w, h);
    paint(&mut c, w, h);
    c
}

fn bench_render_paths(c: &mut Criterion) {
    for (w, h) in SIZES {
        let mut group = c.benchmark_group(format!("canvas_{w}x{h}"));
        group.throughput(Throughput::Elements((w * h) as u64));

        group.bench_function("full_render_to_string", |b| {
            let canvas = painted_canvas(w, h);
            let mut buf = String::new();
            b.iter(|| {
                buf.clear();
                canvas.write_into(&mut buf);
                black_box(buf.len());
            });
        });

        group.bench_function("incremental_clear_redraw_static", |b| {
            // The classic game loop: clear() + redraw the same scene. Every
            // row is written but nothing actually changed, so this measures
            // the snapshot comparison.
            let mut canvas = painted_canvas(w, h);
            let _ = canvas.to_string_dirty();
            let mut buf = String::new();
            b.iter(|| {
                canvas.clear();
                paint(&mut canvas, w, h);
                buf.clear();
                canvas.write_dirty_into(&mut buf);
                black_box(buf.len());
            });
        });

        group.bench_function("incremental_one_cell_moves", |b| {
            let mut canvas = painted_canvas(w, h);
            let _ = canvas.to_string_dirty();
            let mut buf = String::new();
            let mut tick = 0i32;
            let row = h as i32 / 2;
            b.iter(|| {
                let x = tick.rem_euclid(w as i32);
                tick = tick.wrapping_add(1);
                canvas.put(x, row, '@', Some(Rgb::WHITE));
                canvas.put(
                    (x - 1).rem_euclid(w as i32),
                    row,
                    '#',
                    Some(Rgb::new(128, 128, 128)),
                );
                buf.clear();
                canvas.write_dirty_into(&mut buf);
                black_box(buf.len());
            });
        });

        group.bench_function("present_one_cell_moves", |b| {
            let mut canvas = painted_canvas(w, h);
            let mut frame = String::new();
            let _ = canvas.present_dirty_into(&mut frame); // first full paint
            let mut tick = 0i32;
            b.iter(|| {
                let x = tick.rem_euclid(w as i32);
                tick = tick.wrapping_add(1);
                canvas.put(x, 0, '@', Some(Rgb::WHITE));
                frame.clear();
                black_box((canvas.present_dirty_into(&mut frame), frame.len()));
            });
        });

        group.bench_function("present_static_frame", |b| {
            let mut canvas = painted_canvas(w, h);
            let mut frame = String::new();
            let _ = canvas.present_dirty_into(&mut frame);
            b.iter(|| {
                frame.clear();
                black_box(canvas.present_dirty_into(&mut frame));
            });
        });

        group.finish();
    }
}

fn bench_diff_frame(c: &mut Criterion) {
    let (w, h) = (240u32, 80u32);
    let base = painted_canvas(w, h);
    let mut moved = painted_canvas(w, h);
    // A handful of moved cells: the "video has motion" case.
    for i in 0..20i32 {
        moved.put(10 + i, 20, 'X', Some(Rgb::WHITE));
        moved.put(100 + i, 40, 'o', Some(Rgb::RED));
    }
    let prev = base.to_string();
    let next = moved.to_string();

    let mut group = c.benchmark_group("diff_frame_240x80");
    group.throughput(Throughput::Elements((w * h) as u64));
    for (name, granularity) in [
        ("line", DiffGranularity::Line),
        ("cell", DiffGranularity::Cell),
    ] {
        group.bench_with_input(
            BenchmarkId::from_parameter(name),
            &granularity,
            |b, &granularity| {
                let mut patch = String::new();
                b.iter(|| {
                    patch.clear();
                    eger::render::diff_frame_into(
                        black_box(&prev),
                        black_box(&next),
                        granularity,
                        &mut patch,
                    );
                    black_box(patch.len());
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_render_paths, bench_diff_frame);
criterion_main!(benches);
