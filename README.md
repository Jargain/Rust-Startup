# Rust mmp4 to ascii art startup screen

Simple software for turning and editing and mp4 into ascii and applying custom gfx

Custom rendering pipeline:

1. Frame gets put into eger and converted to ansi frame
2. ansi frame gets converted to png
3. png bytes are converted into raw rgba data
4. rgba data is fed into frame which then uses gpu acceleration to apply custom gfx to the frame
5. final frame is added onto writer via ez_ffmpeg
6. writer is converted into final output.mp4
7. gpui window opens and displays the animation
8. if hyprland is installed it talks to the socket in order to float and center the window

keep in mind I knew 0 rust syntax before this little 2 day project so do NOT expect clean or optimized rust code (there is a unhandled error in the hyprland socket task spawner)
