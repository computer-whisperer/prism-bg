//! Small, synchronous readback on the editor's worker. No display or DMA-BUF
//! support is needed. Use the wallpaper render graph, including its textures.
use super::*;
use bytemuck::Zeroable;

pub struct Previews(GpuPool);

impl Previews {
    pub fn new() -> Result<Self> {
        Ok(Self(GpuPool::create(false)?))
    }

    pub fn render(
        &mut self,
        source: &crate::shader::PreparedSource,
        width: u32,
        height: u32,
    ) -> Result<Vec<f16>> {
        let gpu = self.0.any()?;
        let target = Target::new(gpu, width, height)?;
        // Declared after the target so its fence drains before target teardown.
        let mut renderer = ShaderRenderer::new(gpu, &source.graph, &source.textures, 1, false)?;
        renderer.resize(gpu, width, height)?;
        let size = [width as f32, height as f32];
        let audio = AudioUniforms::zeroed();
        // Give feedback passes time to develop a visible trail.
        let feedback = source.graph.buffers.iter().enumerate().any(|(i, pass)| {
            pass.channels.iter().any(|c| match c.source {
                ChannelSource::SelfPrev => true,
                ChannelSource::Buffer(j) => j >= i,
                ChannelSource::Texture(_) => false,
            })
        });
        let frames = if feedback { 72 } else { 1 };
        for frame in 0..frames {
            let uniforms = ShaderUniforms {
                resolution: size,
                output_size: size,
                global_resolution: size,
                time: 4.0 + frame as f32 / 30.0,
                time_delta: if frame == 0 { 0.0 } else { 1.0 / 30.0 },
                frame,
                ref_white: 203.0,
                max_lum: 203.0,
                date: crate::shader::local_date(),
                ..ShaderUniforms::zeroed()
            };
            renderer.render_to(0, RenderDest::Preview(&target), &uniforms, &audio, None)?;
        }
        // SAFETY: slot zero was just submitted. Its fence and the transfer→host
        // barrier make the coherent mapping readable through the end of the copy.
        unsafe {
            gpu.device
                .wait_for_fences(&[renderer.frames[0].fence], true, u64::MAX)?;
            Ok(std::slice::from_raw_parts(
                target.mapped.cast::<f16>(),
                width as usize * height as usize * 4,
            )
            .to_vec())
        }
    }
}

pub(super) struct Target<'a> {
    device: &'a ash::Device,
    image: BufferImage,
    pub(super) extent: vk::Extent2D,
    pub(super) framebuffer: vk::Framebuffer,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

impl<'a> Target<'a> {
    fn new(gpu: &'a Gpu, width: u32, height: u32) -> Result<Self> {
        let device = &gpu.device;
        let image = create_color_image(
            gpu,
            device,
            width,
            height,
            vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let mut target = Self {
            device,
            image,
            extent: vk::Extent2D { width, height },
            framebuffer: vk::Framebuffer::null(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
        };
        let views = [target.image.view];
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(gpu.present_pass)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(1);
        // SAFETY: image uses the present pass's format and matches the extent.
        target.framebuffer = unsafe { device.create_framebuffer(&info, None)? };
        let bytes = width as u64 * height as u64 * 8;
        (target.buffer, target.memory, target.mapped) =
            ShaderRenderer::mapped_buffer(gpu, bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        Ok(target)
    }

    // SAFETY: called in the image pass's command buffer after end_render_pass.
    pub(super) unsafe fn copy_to_host(&self, cb: vk::CommandBuffer) {
        let ready = vk::ImageMemoryBarrier::default()
            .image(self.image.image)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        self.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[ready],
        );
        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            });
        self.device.cmd_copy_image_to_buffer(
            cb,
            self.image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            self.buffer,
            &[copy],
        );
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        self.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[host],
            &[],
            &[],
        );
    }
}

impl Drop for Target<'_> {
    fn drop(&mut self) {
        // SAFETY: renderer has drained. Null handles on partial construction
        // are legal for Vulkan destruction functions.
        unsafe {
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.image.destroy(self.device);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
