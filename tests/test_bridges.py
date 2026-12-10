def test_paired_bootstrap_known_gain_and_cluster_count():
    import math
    from src.bridges.compare import compare
    reference={str(i):{'id':str(i),'target_sha256':str(i//2),'masked_mse':.01*(i+1)} for i in range(6)}
    candidate={k:dict(r,masked_mse=r['masked_mse']/2) for k,r in reference.items()}
    result=compare(reference,candidate,repetitions=100)
    assert result['clean_image_clusters']==3
    expected=10*math.log10(2)
    assert abs(result['delta_masked_psnr_db']-expected)<1e-8
    assert all(abs(v-expected)<1e-8 for v in result['bootstrap_95ci_db'])

def test_large_png_text_and_icc_removed_without_changing_pixels():
    from io import BytesIO
    import numpy as np
    from PIL import Image, PngImagePlugin
    from data.prepare_training import without_png_metadata
    pixels=np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3)
    info=PngImagePlugin.PngInfo(); info.add_text('metadata','x'*1100000,zip=True)
    buffer=BytesIO(); Image.fromarray(pixels).save(buffer,format='PNG',pnginfo=info,icc_profile=b'x'*1100000)
    stripped=without_png_metadata(buffer.getvalue())
    with Image.open(BytesIO(stripped)) as image:
        assert np.array_equal(np.asarray(image),pixels)

def test_validation_subset_includes_both_datasets_despite_manifest_order():
    from src.bridges.selection import validation_indices
    rows=[{'dataset':'clwd'}]*100+[{'dataset':'otr'}]*100
    selected=validation_indices(rows,64,10007)
    assert len(set(selected))==64
    assert sum(i<100 for i in selected)==32
    assert selected==validation_indices(rows,64,10007)
