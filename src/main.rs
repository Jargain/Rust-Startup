use std::{env, io::{Read, Write}, os::{self, unix::net::UnixStream}, path::{self, Path}, process, sync::Arc, time::Duration};

use alhazen_gpui::{PlayerConfig, Source, VideoPlayer, video_view};
use ansee::draw_image;
use anyhow::Result;
use eger::{Config, DitherOptions, EgerError, VideoInfo, probe, video};
use ez_ffmpeg::{Output, PushError, VideoWriter};
use gpui::{*};
use oximedia_vfx::{EffectParams, Frame, VfxError, VideoEffect, presets::LightPresets};
use tokio::time::sleep;

struct Startup {
    video_player: Entity<VideoPlayer>
}

impl Startup {
    fn new(input: Source,cx: &mut Context<Self>) -> Self{
        let config = PlayerConfig { autoplay: true, ..Default::default() };
        let video_player = cx.new(|cx| VideoPlayer::new(input, config, cx));
        cx.observe(&video_player, |_, player, cx| { 
            cx.notify();
        } ).detach();
        Self { video_player }

    }
}

impl Render for Startup {
    fn render(&mut self, window: &mut gpui::Window, cx: &mut gpui::prelude::Context<Self>) -> impl gpui::prelude::IntoElement {
        div().bg(Hsla::black()).size_full().child(video_view(self.video_player.clone()).size_full())
    }
}

fn ansi_to_frame(ansi_text: String) -> Result<Frame>{
    let font = "Liberation Mono".try_into()?;
    let image = draw_image(&ansi_text, font)?;

    let frame = Frame::from_data(image.width(), image.height(), image.as_raw().to_owned())?;
    return Ok(frame);
}

fn apply_bloom_to_frame(frame: Frame) -> Result<Frame, VfxError>{
    let mut glow = LightPresets::subtle_bloom();
    let mut output_frame = Frame::new(frame.width, frame.height).unwrap();
    let result = glow.apply(&frame, &mut output_frame, &EffectParams::new());
    if result.is_ok() {
        return Ok(output_frame);
    }
    Err(result.unwrap_err())
}

async fn get_info(input: &Path) -> VideoInfo{
    let info = probe(input).await.unwrap();

    return info;
}

fn handle_frame(_index: usize, frame: String) -> (Frame, Vec<u8>){

    let frame = ansi_to_frame(frame).unwrap();
    let final_frame = apply_bloom_to_frame(frame).unwrap();
    let final_data_slice = final_frame.data.as_slice();

    return (final_frame.to_owned(), final_data_slice.to_owned());
}

fn map_anyhow_to_edge(_err: PushError) -> EgerError{
    return EgerError::Render("Rendering Issue.".to_string());
}

fn create_optional_writer(writer: Option<VideoWriter>, frame: Frame, fps: f64) -> Option<VideoWriter> {
    if writer.is_some(){
        return writer;
    }
    return Some(VideoWriter::builder(frame.width, frame.height).fps(fps as i32, 1).open(Output::new("output.mp4")).unwrap());
}

async fn render_startup() -> Result<(), Box<dyn std::error::Error>> {
    let input = Path::new("input.mp4");

    let config = Config::builder(eger::MediaType::Video)
    .aspect_ratio_correction(1.0)
    .parallel_threshold(10)
    .dither(DitherOptions::new(eger::DitherMethod::FloydSteinberg))
    .color_depth(eger::prelude::ColorDepth::Ansi256)
    .from_file(input)
    .luminance_method(eger::prelude::LuminanceMethod::Bt709)
    .build()?;


    let mut writer: Option<VideoWriter> = None;
    let info = get_info(input).await;
    let fps: f64 = info.fps;
    let frame_total: u64 = info.frame_count.unwrap();
    video::process_video_frames(
        input,
        Arc::new(config),
        eger::ColorMode::Default,
        |index, frame| {
            let (raster, final_frame_data) = handle_frame(index, frame);
            writer = create_optional_writer(writer.take(), raster, fps);
            if writer.is_some() {
                println!("Writing frame: {} / {}", index, frame_total);
                let result = writer.as_mut().unwrap().write(&final_frame_data.as_slice());
                if result.is_ok(){
                    return Ok(true);
                }
                return Err(result.map_err(map_anyhow_to_edge).unwrap_err());
            } 
            Ok(false)
            
        }
    ).await?;

    if writer.is_some() {
        writer.unwrap().finish()?;
    }
    Ok(())
}

fn float_window() -> Result<()>{

    let pid = process::id();

    let xdg_runtime_dir = env::var("XDG_RUNTIME_DIR").unwrap();
    let his = env::var("HYPRLAND_INSTANCE_SIGNATURE")?;
    

    println!("{}", xdg_runtime_dir);
    println!("{}", his);
    println!("{}", pid);
    let path = format!("{}/hypr/{}/.socket.sock", xdg_runtime_dir, his);

    let mut socket = UnixStream::connect(Path::new(&path)).expect("failed to open hyprland socket");
    let target = format!("pid:{pid}");
    socket.write_all(format!(r#"[[BATCH]]/dispatch hl.dsp.window.float({{ action = "on", window = "{target}" }});dispatch hl.dsp.window.center({{ window = "{target}" }})"#).as_bytes())?;

    socket.shutdown(std::net::Shutdown::Write)?;
    let mut reply = String::new();
    socket.read_to_string(&mut reply)?;
    println!("Reply: {}", reply);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>>{

    render_startup().await?;
    let input = Source::parse("output.mp4").unwrap();
    Application::new().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(600.), px(960.)), cx);
        let opts = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), kind: WindowKind::PopUp,  ..Default::default() };
        cx.open_window(
            opts,
            |_, cx| cx.new(|cx| Startup::new(input, cx)),
        )
        .unwrap();
        cx.activate(true);
        cx.spawn(async move |_| {
            tokio::time::sleep(Duration::from_millis(250)).await;
            println!("floating window now");
            float_window();
        }).detach();
    });

    Ok(())

}
