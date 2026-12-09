// detection/letterbox.rs — fit a frame into the square YOLO input without stretching it

use super::BBox;
use image::{Rgb, RgbImage};

/// How a source frame sits inside the square model input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    /// Uniform scale from source pixels to the resized image inside the canvas.
    pub scale: f32,
    pub pad_left: u32,
    pub pad_top: u32,
    pub resized_w: u32,
    pub resized_h: u32,
    pub input_size: u32,
}

/// Fit `src_w` x `src_h` inside a square of `input_size`, preserving aspect ratio.
pub fn letterbox_params(src_w: u32, src_h: u32, input_size: u32) -> Letterbox {
    let input_size = input_size.max(1);
    let src_w = src_w.max(1);
    let src_h = src_h.max(1);
    let scale = (input_size as f32 / src_w as f32).min(input_size as f32 / src_h as f32);
    let resized_w = ((src_w as f32 * scale).round() as u32).clamp(1, input_size);
    let resized_h = ((src_h as f32 * scale).round() as u32).clamp(1, input_size);
    // Match Ultralytics' border split so a 0.5px remainder goes to the bottom/right.
    let pad_x = (input_size - resized_w) as f32 / 2.0;
    let pad_y = (input_size - resized_h) as f32 / 2.0;
    let pad_left = ((pad_x - 0.1).round().max(0.0) as u32).min(input_size - resized_w);
    let pad_top = ((pad_y - 0.1).round().max(0.0) as u32).min(input_size - resized_h);

    Letterbox {
        scale,
        pad_left,
        pad_top,
        resized_w,
        resized_h,
        input_size,
    }
}

/// Map a YOLO center-format box from letterboxed model space back to source pixels.
pub fn map_box_from_model(
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    letterbox: &Letterbox,
    orig_w: f32,
    orig_h: f32,
) -> Option<BBox> {
    if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
        return None;
    }
    if letterbox.scale <= 0.0 || !letterbox.scale.is_finite() {
        return None;
    }

    let x1 = (cx - w / 2.0 - letterbox.pad_left as f32) / letterbox.scale;
    let y1 = (cy - h / 2.0 - letterbox.pad_top as f32) / letterbox.scale;
    let x2 = (cx + w / 2.0 - letterbox.pad_left as f32) / letterbox.scale;
    let y2 = (cy + h / 2.0 - letterbox.pad_top as f32) / letterbox.scale;
    if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
        return None;
    }

    let bbox = BBox {
        x1: x1.max(0.0),
        y1: y1.max(0.0),
        x2: x2.min(orig_w.max(0.0)),
        y2: y2.min(orig_h.max(0.0)),
    };
    if !bbox.is_finite() || bbox.x2 <= bbox.x1 || bbox.y2 <= bbox.y1 {
        return None;
    }
    Some(bbox)
}

/// Resize `img` into a square canvas. Empty bars are YOLO's gray (114).
pub fn letterbox_image(img: &RgbImage, input_size: u32) -> (RgbImage, Letterbox) {
    let params = letterbox_params(img.width(), img.height(), input_size);
    let resized = image::imageops::resize(
        img,
        params.resized_w,
        params.resized_h,
        image::imageops::FilterType::Triangle,
    );
    let mut canvas =
        RgbImage::from_pixel(params.input_size, params.input_size, Rgb([114, 114, 114]));
    for y in 0..params.resized_h {
        for x in 0..params.resized_w {
            let pixel = *resized.get_pixel(x, y);
            canvas.put_pixel(x + params.pad_left, y + params.pad_top, pixel);
        }
    }
    (canvas, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_of_16_by_9_uses_one_scale_and_vertical_padding() {
        let lb = letterbox_params(1280, 720, 640);
        assert!(
            (lb.scale - 0.5).abs() < 1e-6,
            "scale should preserve aspect, got {}",
            lb.scale
        );
        assert_eq!(lb.resized_w, 640);
        assert_eq!(lb.resized_h, 360);
        assert_eq!(lb.pad_left, 0);
        assert_eq!(lb.pad_top, 140);
    }

    #[test]
    fn letterbox_maps_a_model_box_back_onto_the_original_frame() {
        let lb = letterbox_params(1280, 720, 640);
        // 20x20 model box whose top sits 10px below the gray bar (pad_top = 140).
        let bbox = map_box_from_model(100.0, 160.0, 20.0, 20.0, &lb, 1280.0, 720.0).unwrap();
        assert!((bbox.x1 - 180.0).abs() < 1e-3, "x1={}", bbox.x1);
        assert!((bbox.y1 - 20.0).abs() < 1e-3, "y1={}", bbox.y1);
        assert!((bbox.x2 - 220.0).abs() < 1e-3, "x2={}", bbox.x2);
        assert!((bbox.y2 - 60.0).abs() < 1e-3, "y2={}", bbox.y2);
    }

    #[test]
    fn letterbox_round_trip_preserves_a_box_on_widescreen_footage() {
        let lb = letterbox_params(1920, 1080, 640);
        assert!((lb.scale - (640.0 / 1920.0)).abs() < 1e-6);
        assert_eq!(lb.pad_top, 140);
        assert_eq!(lb.pad_left, 0);
        assert_eq!(lb.resized_w, 640);
        assert_eq!(lb.resized_h, 360);

        let orig = BBox {
            x1: 100.0,
            y1: 80.0,
            x2: 180.0,
            y2: 200.0,
        };
        let cx = (orig.x1 + orig.x2) / 2.0 * lb.scale + lb.pad_left as f32;
        let cy = (orig.y1 + orig.y2) / 2.0 * lb.scale + lb.pad_top as f32;
        let mapped = map_box_from_model(
            cx,
            cy,
            orig.width() * lb.scale,
            orig.height() * lb.scale,
            &lb,
            1920.0,
            1080.0,
        )
        .unwrap();
        assert!((mapped.x1 - orig.x1).abs() < 1e-3, "x1={}", mapped.x1);
        assert!((mapped.y1 - orig.y1).abs() < 1e-3, "y1={}", mapped.y1);
        assert!((mapped.x2 - orig.x2).abs() < 1e-3, "x2={}", mapped.x2);
        assert!((mapped.y2 - orig.y2).abs() < 1e-3, "y2={}", mapped.y2);
    }

    #[test]
    fn letterbox_pads_widescreen_instead_of_stretching_pixels() {
        let mut img = RgbImage::from_pixel(4, 2, Rgb([0, 0, 255]));
        img.put_pixel(0, 0, Rgb([255, 0, 0]));
        let (canvas, params) = letterbox_image(&img, 4);
        assert_eq!(canvas.dimensions(), (4, 4));
        assert_eq!(params.resized_h, 2);
        assert_eq!(params.pad_top, 1);
        assert_eq!(canvas.get_pixel(0, 0).0, [114, 114, 114]);
        assert_eq!(canvas.get_pixel(0, 1).0, [255, 0, 0]);
    }
}
