from .prompt_gen.prompt_list import MpiPromptList
from .prompt_gen.prompt_list_selector import MpiPromptListSelector
from .prompt_gen.prompt_processor import MpiPromptProcessor
from .prompt_gen.prompt_chain_selector import MpiPromptChainSelector
from .prompt_gen.prompt_list_join import MpiPromptListJoin
from .prompt_gen.has_options import MpiHasOptions
from .prompt_gen.prompt_bridge import MpiPromptBridge
from .prompt_gen.prompt_override import (
    MpiPromptOverride,
    MpiPromptOverrideSeed,
)
from .prompt_gen.display_prompts import MpiDisplayPrompt
from .prompt_gen.rand_prompt_gen import (
    MpiRandPromptGenOrder,
    MpiRandPromptGenOverrideSection,
    MpiRandPromptGenOverrideList,
    MpiRandPromptGen,
    MpiRandPromptGenSave,
)
from .batch_text_replace import MpiBatchTextReplace
from .add_image_to_list import MpiAddImageToList
from .logger import MpiLogger, MpiExecLogger
from .img import (
    MpiBboxToMask,
    MpiScaledDimensions,
    MpiAspectRatio,
    MpiGetImageAtIndex,
    MpiMaskDebugInfo,
    MpiMaskPreview,
    MpiGridDimensions,
    MpiUpscaleModelScale,
    MpiLoadImageFromPath,
    MpiLoadImage,
    MpiCrop,
    MpiMaskSquareBbox,
    MpiMaskBbox,
    MpiMaskFillHoles,
    MpiBox,
    MpiFromBox,
    MpiBoxCrop,
    MpiBoxMask,
    MpiInpaintHeal,
    MpiImageSplice,
    MpiImageColorSpaceChunked,
    MpiImageFromBatchView,
    MpiImageReflectPad,
    MpiImageScalePadColorChunked,
    MpiSaveVideoChunked,
    MpiSaveExrChunked,
)
from .text_list_replace import MpiTextListReplace
from .text_list_join import MpiTextListJoin
from .normalize_value import MpiNormalizeValue
from .logic import (
    MpiRoundToMultiple,
    MpiRoundToMultipleRes,
    MpiCompare,
    MpiConvert,
    MpiBoolean,
    MpiSimpleBoolean,
    MpiBooleanCompare,
    MpiBooleanInvert,
    MpiFloat,
    MpiInt,
    MpiString,
    MpiText,
    MpiListCount,
    MpiListRange,
    MpiTextContains,
    MpiReroute,
    MpiAnyBlocker,
    MpiBlocker,
    MpiIsListEmpty,
    MpiBlockIfEmptyList,
    MpiAnyChecker,
    MpiSeedPassthrough,
    MpiConditioningReroute,
)
from .math import MpiMath, MpiExpoFloat, MpiClamp
from .switches import (
    MpiStringInvSwitch,
    MpiAnyInvSwitch,
    MpiLoraSwitch,
    MpiAnySwitch,
    MpiAnySwitch10,
    MpiPacker,
    MpiUnpacker,
    MpiPacker10,
    MpiUnpacker10,
    MpiPacker2,
    MpiUnpacker2,
    MpiComparePacks,
)
from .loras import (
    MpiDoubleLora,
    MpiLoraModel,
    MpiLoraModelClip,
    MpiStyleSelector,
    MpiStyleLoras,
)
from .json import MpiJsonLoad, MpiJsonSave
from .if_else import (
    MpiIfElse,
    MpiIfElseInverted,
    MpiIfElseProbability,
    MpiIfElseProbabilityInverted,
)
from .checkpoint import MpiFromCheckpoint, MpiToChekPoint
from .multi_text import (
    MpiMultiTextX2,
    MpiMultiTextX3,
    MpiMultiTextX4,
    MpiMultiTextX5,
)
from .wan import MpiWanFrames, MpiWanSeconds
from .wan_masked import MpiWanMaskedVideo
from .speech import MpiSpeechToText
from .h3 import MpiH3DecodeAV, MpiH3EncodeAV, MpiH3ImageToVideo, MpiH3Length, MpiH3MaskedPrefix, MpiH3PinFirstFrame, MpiH3References
from .h3_keyframes import MpiH3AddGuides, MpiH3LevelGuide
from .h3_prune import MpiH3PruneRefs
from .bernini import MpiBerniniConditioning, MpiBerniniLength
from .flux3 import MpiFlux3References
from .flux3_prune import MpiFlux3PruneRefs
from .qwen21_prune import MpiQwen21PruneRefs
from .ph3 import MpiPH3ImageConditioning, MpiPH3Sigmas, MpiPH3UpsamplerImages
from .vram import MpiClearVram, MpiClearVramEnd
from .decode_save import MpiDecodeSaveVideo
from .people import MpiPeopleKeep, MpiDecodeSaveVideoPeople
from .h3_encode_stream import MpiH3EncodeVideoFile
from .sampler import MpiChainedWindowSampler, MpiStepWindowedSampler, MpiWindowedSampler
from .video import MpiAudioRange, MpiAudioSplice, MpiHasAudio, MpiSaveVideo, MpiLoadVideo, MpiLoadAudio, MpiLoadVideoUpload, MpiLoadAudioUpload
from .latent import MpiSaveLatent, MpiLoadLatent, MpiStageLatents, MpiLatentUpscale, MpiH3WindowJoin
from .preview import MpiVideoSamplingPreview, MpiTinyVaeLoader
from .splat import MpiBrushTrain
from .scene import MpiPanoDepth, MpiLiftDepth, MpiMeasurePicture, MpiWrapPad, MpiWrapCrop, MpiWrapSoften, MpiWrapCutMerge
from .grade import MpiGradeMatch, MpiGradeBack
from .lipsync import MpiFaceTrackCrop, MpiFaceTrackPaste, MpiAudioMatchLoudness
from .region import MpiRegionTrack
from .face_video import MpiFaceTrackCropVideo, MpiFaceTrackPasteVideo
from .matte_video import MpiSaveVideoMatte
from .detailer import (
    NODE_CLASS_MAPPINGS as DETAILER_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as DETAILER_DISPLAY_NAME_MAPPINGS,
)
from .pano import (
    NODE_CLASS_MAPPINGS as PANO_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as PANO_DISPLAY_NAME_MAPPINGS,
)
from .stems import (
    NODE_CLASS_MAPPINGS as STEMS_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as STEMS_DISPLAY_NAME_MAPPINGS,
)
from .rife import (
    NODE_CLASS_MAPPINGS as RIFE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as RIFE_DISPLAY_NAME_MAPPINGS,
)
from .rife.stream import (
    NODE_CLASS_MAPPINGS as RIFE_STREAM_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as RIFE_STREAM_DISPLAY_NAME_MAPPINGS,
)
from .rife.repair import (
    NODE_CLASS_MAPPINGS as RIFE_REPAIR_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as RIFE_REPAIR_DISPLAY_NAME_MAPPINGS,
)
from .upscale_video import (
    NODE_CLASS_MAPPINGS as UPSCALE_VIDEO_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as UPSCALE_VIDEO_DISPLAY_NAME_MAPPINGS,
)
from .depth import (
    NODE_CLASS_MAPPINGS as DEPTH_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as DEPTH_DISPLAY_NAME_MAPPINGS,
)
from .kj import (
    NODE_CLASS_MAPPINGS as KJ_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as KJ_DISPLAY_NAME_MAPPINGS,
)
from .usdu import (
    NODE_CLASS_MAPPINGS as USDU_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as USDU_DISPLAY_NAME_MAPPINGS,
)
from .cropstitch import (
    NODE_CLASS_MAPPINGS as CROPSTITCH_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as CROPSTITCH_DISPLAY_NAME_MAPPINGS,
)
from .lanpaint import (
    NODE_CLASS_MAPPINGS as LANPAINT_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as LANPAINT_DISPLAY_NAME_MAPPINGS,
)
from .loop import (
    NODE_CLASS_MAPPINGS as LOOP_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as LOOP_DISPLAY_NAME_MAPPINGS,
)
from .krea2edit import (
    NODE_CLASS_MAPPINGS as KREA2EDIT_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as KREA2EDIT_DISPLAY_NAME_MAPPINGS,
)

# TEST NODES
# from .dynamic_combo import MpiDynamicCombo
# from .test_dummy import MpiDummyToggleNode
# from .subgraph_test import MpiSubGraphTest


NODE_CLASS_MAPPINGS = {
    "MpiBatchTextReplace": MpiBatchTextReplace,
    "MpiBboxToMask": MpiBboxToMask,
    "MpiAddImageToList": MpiAddImageToList,
    "MpiLogger": MpiLogger,
    "MpiExecLogger": MpiExecLogger,
    "MpiScaledDimensions": MpiScaledDimensions,
    "MpiTextListReplace": MpiTextListReplace,
    "MpiTextListJoin": MpiTextListJoin,
    "MpiPromptList": MpiPromptList,
    "MpiPromptListSelector": MpiPromptListSelector,
    "MpiPromptProcessor": MpiPromptProcessor,
    "MpiNormalizeValue": MpiNormalizeValue,
    "MpiExpoFloat": MpiExpoFloat,
    "MpiPromptChainSelector": MpiPromptChainSelector,
    "MpiPromptListJoin": MpiPromptListJoin,
    "MpiRoundToMultiple": MpiRoundToMultiple,
    "MpiRoundToMultipleRes": MpiRoundToMultipleRes,
    "MpiCompare": MpiCompare,
    "MpiConvert": MpiConvert,
    "MpiMath": MpiMath,
    "MpiClamp": MpiClamp,
    "MpiBoolean": MpiBoolean,
    "MpiSimpleBoolean": MpiSimpleBoolean,
    "MpiBooleanCompare": MpiBooleanCompare,
    "MpiBooleanInvert": MpiBooleanInvert,
    "MpiFloat": MpiFloat,
    "MpiInt": MpiInt,
    "MpiString": MpiString,
    "MpiText": MpiText,
    "MpiListCount": MpiListCount,
    "MpiListRange": MpiListRange,
    "MpiTextContains": MpiTextContains,
    "MpiReroute": MpiReroute,
    "MpiAnyBlocker": MpiAnyBlocker,
    "MpiBlockIfEmpty": MpiAnyBlocker,  # alias: keeps pre-rename saved workflows loading
    "MpiBlocker": MpiBlocker,
    "MpiIsListEmpty": MpiIsListEmpty,
    "MpiBlockIfEmptyList": MpiBlockIfEmptyList,
    "MpiAnyChecker": MpiAnyChecker,
    "MpiSeedPassthrough": MpiSeedPassthrough,
    "MpiConditioningReroute": MpiConditioningReroute,
    "MpiDisplayPrompt": MpiDisplayPrompt,
    "MpiHasOptions": MpiHasOptions,
    "MpiPromptBridge": MpiPromptBridge,
    "MpiPromptBridge": MpiPromptBridge,
    "MpiStringInvSwitch": MpiStringInvSwitch,
    "MpiAnyInvSwitch": MpiAnyInvSwitch,
    "MpiLoraSwitch": MpiLoraSwitch,
    "MpiAnySwitch": MpiAnySwitch,
    "MpiAnySwitch10": MpiAnySwitch10,
    "MpiPacker": MpiPacker,
    "MpiUnpacker": MpiUnpacker,
    "MpiPacker10": MpiPacker10,
    "MpiUnpacker10": MpiUnpacker10,
    "MpiPacker2": MpiPacker2,
    "MpiUnpacker2": MpiUnpacker2,
    "MpiComparePacks": MpiComparePacks,
    "MpiDoubleLora": MpiDoubleLora,
    "MpiLoraModel": MpiLoraModel,
    "MpiLoraModelClip": MpiLoraModelClip,
    "MpiStyleSelector": MpiStyleSelector,
    "MpiStyleLoras": MpiStyleLoras,
    "MpiAspectRatio": MpiAspectRatio,
    "MpiGetImageAtIndex": MpiGetImageAtIndex,
    "MpiUpscaleModelScale": MpiUpscaleModelScale,
    "MpiLoadImageFromPath": MpiLoadImageFromPath,
    "MpiLoadImage": MpiLoadImage,
    "MpiCrop": MpiCrop,
    "MpiImageSplice": MpiImageSplice,
    "MpiImageColorSpaceChunked": MpiImageColorSpaceChunked,
    "MpiImageFromBatchView": MpiImageFromBatchView,
    "MpiImageReflectPad": MpiImageReflectPad,
    "MpiImageScalePadColorChunked": MpiImageScalePadColorChunked,
    "MpiSaveVideoChunked": MpiSaveVideoChunked,
    "MpiSaveExrChunked": MpiSaveExrChunked,
    "MpiMaskSquareBbox": MpiMaskSquareBbox,
    "MpiMaskBbox": MpiMaskBbox,
    "MpiMaskFillHoles": MpiMaskFillHoles,
    "MpiBox": MpiBox,
    "MpiFromBox": MpiFromBox,
    "MpiBoxCrop": MpiBoxCrop,
    "MpiBoxMask": MpiBoxMask,
    "MpiInpaintHeal": MpiInpaintHeal,
    "MpiPromptOverride": MpiPromptOverride,
    "MpiPromptOverrideSeed": MpiPromptOverrideSeed,
    "MpiJsonLoad": MpiJsonLoad,
    "MpiJsonSave": MpiJsonSave,
    "MpiRandPromptGenOrder": MpiRandPromptGenOrder,
    "MpiRandPromptGenOverrideSection": MpiRandPromptGenOverrideSection,
    "MpiRandPromptGenOverrideList": MpiRandPromptGenOverrideList,
    "MpiRandPromptGenSave": MpiRandPromptGenSave,
    "MpiRandPromptGen": MpiRandPromptGen,
    "MpiIfElse": MpiIfElse,
    "MpiIfElseInverted": MpiIfElseInverted,
    "MpiIfElseProbability": MpiIfElseProbability,
    "MpiIfElseProbabilityInverted": MpiIfElseProbabilityInverted,
    "MpiFromCheckpoint": MpiFromCheckpoint,
    "MpiToChekPoint": MpiToChekPoint,
    "MpiMultiTextX2": MpiMultiTextX2,
    "MpiMultiTextX3": MpiMultiTextX3,
    "MpiMultiTextX4": MpiMultiTextX4,
    "MpiMultiTextX5": MpiMultiTextX5,
    "MpiMaskDebugInfo": MpiMaskDebugInfo,
    "MpiMaskPreview": MpiMaskPreview,
    "MpiGridDimensions": MpiGridDimensions,
    "MpiWanFrames": MpiWanFrames,
    "MpiWanSeconds": MpiWanSeconds,
    "MpiWanMaskedVideo": MpiWanMaskedVideo,
    "MpiSpeechToText": MpiSpeechToText,
    "MpiH3AddGuides": MpiH3AddGuides,
    "MpiH3LevelGuide": MpiH3LevelGuide,
    "MpiH3DecodeAV": MpiH3DecodeAV,
    "MpiH3EncodeAV": MpiH3EncodeAV,
    "MpiH3ImageToVideo": MpiH3ImageToVideo,
    "MpiH3Length": MpiH3Length,
    "MpiH3MaskedPrefix": MpiH3MaskedPrefix,
    "MpiH3PinFirstFrame": MpiH3PinFirstFrame,
    "MpiH3References": MpiH3References,
    "MpiH3PruneRefs": MpiH3PruneRefs,
    "MpiBerniniConditioning": MpiBerniniConditioning,
    "MpiBerniniLength": MpiBerniniLength,
    "MpiFlux3References": MpiFlux3References,
    "MpiFlux3PruneRefs": MpiFlux3PruneRefs,
    "MpiQwen21PruneRefs": MpiQwen21PruneRefs,
    "MpiPH3ImageConditioning": MpiPH3ImageConditioning,
    "MpiPH3UpsamplerImages": MpiPH3UpsamplerImages,
    "MpiPH3Sigmas": MpiPH3Sigmas,
    "MpiClearVram": MpiClearVram,
    "MpiClearVramEnd": MpiClearVramEnd,
    "MpiWindowedSampler": MpiWindowedSampler,
    "MpiStepWindowedSampler": MpiStepWindowedSampler,
    "MpiChainedWindowSampler": MpiChainedWindowSampler,
    "MpiAudioRange": MpiAudioRange,
    "MpiAudioSplice": MpiAudioSplice,
    "MpiHasAudio": MpiHasAudio,
    "MpiSaveVideo": MpiSaveVideo,
    "MpiDecodeSaveVideo": MpiDecodeSaveVideo,
    "MpiPeopleKeep": MpiPeopleKeep,
    "MpiDecodeSaveVideoPeople": MpiDecodeSaveVideoPeople,
    "MpiH3EncodeVideoFile": MpiH3EncodeVideoFile,
    "MpiLoadVideo": MpiLoadVideo,
    "MpiLoadAudio": MpiLoadAudio,
    "MpiLoadVideoUpload": MpiLoadVideoUpload,
    "MpiLoadAudioUpload": MpiLoadAudioUpload,
    "MpiSaveLatent": MpiSaveLatent,
    "MpiLoadLatent": MpiLoadLatent,
    "MpiStageLatents": MpiStageLatents,
    "MpiLatentUpscale": MpiLatentUpscale,
    "MpiH3WindowJoin": MpiH3WindowJoin,
    "MpiVideoSamplingPreview": MpiVideoSamplingPreview,
    "MpiTinyVaeLoader": MpiTinyVaeLoader,
    "MpiBrushTrain": MpiBrushTrain,
    "MpiPanoDepth": MpiPanoDepth,
    "MpiLiftDepth": MpiLiftDepth,
    "MpiMeasurePicture": MpiMeasurePicture,
    "MpiWrapPad": MpiWrapPad,
    "MpiWrapCrop": MpiWrapCrop,
    "MpiWrapSoften": MpiWrapSoften,
    "MpiWrapCutMerge": MpiWrapCutMerge,
    "MpiGradeMatch": MpiGradeMatch,
    "MpiGradeBack": MpiGradeBack,
    "MpiFaceTrackCrop": MpiFaceTrackCrop,
    "MpiFaceTrackPaste": MpiFaceTrackPaste,
    "MpiFaceTrackCropVideo": MpiFaceTrackCropVideo,
    "MpiFaceTrackPasteVideo": MpiFaceTrackPasteVideo,
    "MpiSaveVideoMatte": MpiSaveVideoMatte,
    "MpiAudioMatchLoudness": MpiAudioMatchLoudness,
    "MpiRegionTrack": MpiRegionTrack,
    # TESTS
    # "MpiDummyToggleNode": MpiDummyToggleNode,
    # "MpiDynamicCombo": MpiDynamicCombo,
    # "MpiSubGraphTest": MpiSubGraphTest,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MpiBatchTextReplace": "Mpi Batch Text Replace",
    "MpiBboxToMask": "Mpi Bbox To Mask",
    "MpiAddImageToList": "Mpi Add Image to List",
    "MpiLogger": "Mpi Logger",
    "MpiExecLogger": "Mpi Exec Logger",
    "MpiScaledDimensions": "Mpi Scaled Dimensions",
    "MpiTextListReplace": "Mpi Text List Replace",
    "MpiTextListJoin": "Mpi Text List Join",
    "MpiPromptList": "Mpi Prompt List",
    "MpiPromptListSelector": "Mpi Prompt List Selector",
    "MpiPromptProcessor": "Mpi Prompt Processor",
    "MpiNormalizeValue": "Mpi Normalize Value",
    "MpiExpoFloat": "Mpi Expo Float",
    "MpiPromptChainSelector": "Mpi Prompt Chain Selector",
    "MpiPromptListJoin": "Mpi Prompt List Join",
    "MpiRoundToMultiple": "Mpi Round To Multiple",
    "MpiRoundToMultipleRes": "Mpi Round To Multiple Res",
    "MpiCompare": "Mpi Compare",
    "MpiConvert": "Mpi Convert",
    "MpiMath": "Mpi Math",
    "MpiClamp": "Mpi Clamp",
    "MpiBoolean": "Mpi Boolean",
    "MpiSimpleBoolean": "Mpi Simple Bool",
    "MpiBooleanCompare": "Mpi Boolean Compare",
    "MpiBooleanInvert": "Mpi Boolean Invert",
    "MpiFloat": "Mpi Float",
    "MpiInt": "Mpi Int",
    "MpiString": "Mpi String",
    "MpiText": "Mpi Text",
    "MpiListCount": "Mpi List Count",
    "MpiListRange": "Mpi List Range",
    "MpiTextContains": "Mpi Text Contains",
    "MpiReroute": "Mpi Reroute",
    "MpiAnyBlocker": "Mpi Any Blocker",
    "MpiBlockIfEmpty": "Mpi Any Blocker",
    "MpiBlocker": "Mpi Blocker",
    "MpiIsListEmpty": "Mpi Is List Empty",
    "MpiBlockIfEmptyList": "Mpi Block If Empty List",
    "MpiAnyChecker": "Mpi Any Checker",
    "MpiSeedPassthrough": "Mpi Seed Passthrough",
    "MpiConditioningReroute": "Mpi Conditioning Reroute",
    "MpiDisplayPrompt": "Mpi Prompt Display",
    "MpiHasOptions": "Mpi Has Options",
    "MpiPromptBridge": "Mpi Prompt Bridge",
    "MpiLoraSwitch": "Mpi Lora Switch",
    "MpiAnySwitch": "Mpi Any Switch",
    "MpiAnySwitch10": "Mpi Any Switch 10",
    "MpiStringInvSwitch": "Mpi String Inverted Switch",
    "MpiAnyInvSwitch": "Mpi Any Inverted Switch",
    "MpiPacker": "Mpi Packer",
    "MpiUnpacker": "Mpi Unpacker",
    "MpiPacker10": "Mpi Packer 10",
    "MpiUnpacker10": "Mpi Unpacker 10",
    "MpiPacker2": "Mpi Packer 2",
    "MpiUnpacker2": "Mpi Unpacker 2",
    "MpiComparePacks": "Mpi Compare Packs",
    "MpiDoubleLora": "Mpi Double Lora Loader",
    "MpiLoraModel": "Mpi Lora Model",
    "MpiLoraModelClip": "Mpi Lora Model Clip",
    "MpiStyleSelector": "Mpi Style Selector",
    "MpiStyleLoras": "Mpi Style Loras",
    "MpiAspectRatio": "Mpi Get Aspect Ratio",
    "MpiGetImageAtIndex": "Mpi Get Image At Index",
    "MpiUpscaleModelScale": "Mpi Upscale Model Scale",
    "MpiLoadImageFromPath": "Mpi Load Image From Path",
    "MpiLoadImage": "Mpi Load Image",
    "MpiCrop": "Mpi Crop",
    "MpiImageSplice": "Mpi Image Splice",
    "MpiImageColorSpaceChunked": "Mpi Image Color Space (Chunked)",
    "MpiImageFromBatchView": "Mpi Image From Batch (View)",
    "MpiImageReflectPad": "Mpi Image Reflect Pad",
    "MpiImageScalePadColorChunked": "Mpi Image Scale Pad Color (Chunked)",
    "MpiSaveVideoChunked": "Mpi Save Video (Chunked)",
    "MpiSaveExrChunked": "Mpi Save EXR (Chunked)",
    "MpiMaskSquareBbox": "Mpi Mask Square Bbox",
    "MpiMaskBbox": "Mpi Mask Bbox",
    "MpiMaskFillHoles": "Mpi Mask Fill Holes",
    "MpiBox": "Mpi Box",
    "MpiFromBox": "Mpi From Box",
    "MpiBoxCrop": "Mpi Box Crop",
    "MpiBoxMask": "Mpi Box Mask",
    "MpiInpaintHeal": "Mpi Inpaint Heal",
    "MpiGridDimensions": "Mpi Grid Dimensions",
    "MpiPromptOverride": "Mpi Prompt Override",
    "MpiPromptOverrideSeed": "Mpi Prompt Override Seed",
    "MpiJsonLoad": "Mpi Json Load",
    "MpiJsonSave": "Mpi Json Save",
    "MpiRandPromptGen": "Mpi RandPromptGen",
    "MpiRandPromptGenSave": "Mpi RandPromptGen Save",
    "MpiRandPromptGenOrder": "Mpi RandPromptGen Order",
    "MpiRandPromptGenOverrideSection": "Mpi RandPromptGen Override Section",
    "MpiRandPromptGenOverrideList": "Mpi RandPromptGen Override List",
    "MpiIfElse": "Mpi If Else",
    "MpiIfElseProbability": "Mpi If Else Probability",
    "MpiIfElseProbabilityInverted": "Mpi If Else Probability Inverted",
    "MpiIfElseInverted": "Mpi If Else Inverted",
    "MpiFromCheckpoint": "Mpi From Checkpoint",
    "MpiToChekPoint": "Mpi To ChekPoint",
    "MpiMultiTextX2": "Mpi Multi Text x2",
    "MpiMultiTextX3": "Mpi Multi Text x3",
    "MpiMultiTextX4": "Mpi Multi Text x4",
    "MpiMultiTextX5": "Mpi Multi Text x5",
    "MpiMaskDebugInfo": "Mpi Mask Debug Info",
    "MpiMaskPreview": "Mpi Mask Preview",
    "MpiWanFrames": "Mpi Wan Frames",
    "MpiWanSeconds": "Mpi Wan Seconds",
    "MpiWanMaskedVideo": "Mpi Wan Masked Video",
    "MpiSpeechToText": "Mpi Speech To Text",
    "MpiH3AddGuides": "Mpi H3 Add Guides",
    "MpiH3LevelGuide": "Mpi H3 Level Guide",
    "MpiH3DecodeAV": "Mpi H3 Decode AV",
    "MpiH3EncodeAV": "Mpi H3 Encode AV",
    "MpiH3ImageToVideo": "Mpi H3 Image To Video",
    "MpiH3Length": "Mpi H3 Length",
    "MpiH3MaskedPrefix": "Mpi H3 Masked Prefix",
    "MpiH3PinFirstFrame": "Mpi H3 Pin First Frame",
    "MpiH3References": "Mpi H3 References",
    "MpiH3PruneRefs": "Mpi H3 Prune References",
    "MpiBerniniConditioning": "Mpi Bernini Conditioning",
    "MpiBerniniLength": "Mpi Bernini Length",
    "MpiFlux3References": "Mpi FLUX 3 References",
    "MpiFlux3PruneRefs": "Mpi FLUX 3 Prune References",
    "MpiQwen21PruneRefs": "Mpi Qwen-Image 2.1 Prune References",
    "MpiPH3ImageConditioning": "Mpi P-H3 Image Conditioning",
    "MpiPH3UpsamplerImages": "Mpi P-H3 Upsampler Images",
    "MpiPH3Sigmas": "Mpi P-H3 Sigmas (denoise)",
    "MpiClearVram": "Mpi Clear Vram",
    "MpiClearVramEnd": "Mpi Clear Vram End",
    "MpiWindowedSampler": "Mpi Windowed Sampler",
    "MpiStepWindowedSampler": "Mpi Step Windowed Sampler",
    "MpiChainedWindowSampler": "Mpi Chained Window Sampler",
    "MpiAudioRange": "Mpi Audio Range",
    "MpiAudioSplice": "Mpi Audio Splice",
    "MpiHasAudio": "Mpi Has Audio",
    "MpiSaveVideo": "Mpi Save Video",
    "MpiDecodeSaveVideo": "Mpi VAE Decode + Save Video (Streaming)",
    "MpiPeopleKeep": "Mpi People Keep",
    "MpiDecodeSaveVideoPeople": "Mpi VAE Decode + Save Video (Keep People)",
    "MpiH3EncodeVideoFile": "Mpi H3 Encode Video File (Streaming)",
    "MpiLoadVideo": "Mpi Load Video",
    "MpiLoadAudio": "Mpi Load Audio",
    "MpiLoadVideoUpload": "Mpi Load Video Upload",
    "MpiLoadAudioUpload": "Mpi Load Audio Upload",
    "MpiSaveLatent": "Mpi Save Latent",
    "MpiLoadLatent": "Mpi Load Latent",
    "MpiStageLatents": "Mpi Stage Latents",
    "MpiLatentUpscale": "Mpi Latent Upscale",
    "MpiH3WindowJoin": "Mpi H3 Window Join",
    "MpiVideoSamplingPreview": "Mpi Video Sampling Preview",
    "MpiTinyVaeLoader": "Mpi Tiny Vae Loader",
    "MpiBrushTrain": "Mpi Brush Train",
    "MpiPanoDepth": "Mpi Pano Depth",
    "MpiLiftDepth": "Mpi Lift Depth",
    "MpiMeasurePicture": "Mpi Measure Picture",
    "MpiWrapPad": "Mpi Wrap Pad",
    "MpiWrapCrop": "Mpi Wrap Crop",
    "MpiWrapSoften": "Mpi Wrap Soften",
    "MpiWrapCutMerge": "Mpi Wrap Cut Merge",
    "MpiGradeMatch": "Mpi Grade Match",
    "MpiGradeBack": "Mpi Grade Back",
    "MpiFaceTrackCrop": "Mpi Face Track Crop",
    "MpiFaceTrackPaste": "Mpi Face Track Paste",
    "MpiFaceTrackCropVideo": "Mpi Face Track Crop Video",
    "MpiFaceTrackPasteVideo": "Mpi Face Track Paste Video",
    "MpiSaveVideoMatte": "Mpi Save Video Matte",
    "MpiAudioMatchLoudness": "Mpi Audio Match Loudness",
    "MpiRegionTrack": "Mpi Region Track",
}

NODE_CLASS_MAPPINGS.update(DETAILER_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(DETAILER_DISPLAY_NAME_MAPPINGS)
for _classes, _names in (
    (PANO_CLASS_MAPPINGS, PANO_DISPLAY_NAME_MAPPINGS),
    (STEMS_CLASS_MAPPINGS, STEMS_DISPLAY_NAME_MAPPINGS),
    (RIFE_CLASS_MAPPINGS, RIFE_DISPLAY_NAME_MAPPINGS),
    (RIFE_STREAM_CLASS_MAPPINGS, RIFE_STREAM_DISPLAY_NAME_MAPPINGS),
    (RIFE_REPAIR_CLASS_MAPPINGS, RIFE_REPAIR_DISPLAY_NAME_MAPPINGS),
    (UPSCALE_VIDEO_CLASS_MAPPINGS, UPSCALE_VIDEO_DISPLAY_NAME_MAPPINGS),
    (DEPTH_CLASS_MAPPINGS, DEPTH_DISPLAY_NAME_MAPPINGS),
    (KJ_CLASS_MAPPINGS, KJ_DISPLAY_NAME_MAPPINGS),
    (USDU_CLASS_MAPPINGS, USDU_DISPLAY_NAME_MAPPINGS),
    (CROPSTITCH_CLASS_MAPPINGS, CROPSTITCH_DISPLAY_NAME_MAPPINGS),
    (LANPAINT_CLASS_MAPPINGS, LANPAINT_DISPLAY_NAME_MAPPINGS),
    (KREA2EDIT_CLASS_MAPPINGS, KREA2EDIT_DISPLAY_NAME_MAPPINGS),
    (LOOP_CLASS_MAPPINGS, LOOP_DISPLAY_NAME_MAPPINGS),
):
    NODE_CLASS_MAPPINGS.update(_classes)
    NODE_DISPLAY_NAME_MAPPINGS.update(_names)

WEB_DIRECTORY = "./web"

# Per-prompt peak RAM/VRAM for Cubric Studio's per-machine clip length (MPI-1448).
from .memory_probe import start as _start_memory_probe
_start_memory_probe()

# A vae_approx decoder ComfyUI cannot load falls back to the colour preview (MPI-1467).
from .preview_guard import install as _install_preview_guard
_install_preview_guard()

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
