"""CPU-only RVC control, timing and privacy tests. Uses no real model or GPU."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'app'),str(ROOT/'voicerig_workers')]
from voicerig.conversion import LiveRvc
from voicerig.vc_bridge import AsyncVcBridge
from voicerig.vc_protocol import WorkerState, Frame, MsgType
from rvc_v2_cuda import RvcV2Config, RvcV2CudaPipeline, CudaWorkerError
from vc_worker_cuda import VcWorkerServer


class AdapterChecks(unittest.TestCase):
    def test_missing_model_closed_even_at_zero_mix(self):
        with tempfile.TemporaryDirectory() as d:
            vc = LiveRvc(d,480)
            vc.start()
            self.assertIn('Missing',vc.status)
            self.assertFalse(vc.ready)
            self.assertEqual(vc.process(b'AB'*480,mix=0),bytes(960))
            vc.close()

    def test_model_shape_and_switching_to_full_replacement(self):
        with tempfile.TemporaryDirectory() as d, patch('voicerig.conversion.AsyncVcBridge') as ctor:
            for f in ('rvc_v2_net_g.onnx','contentvec_768_l12.onnx','rmvpe.onnx'):
                (Path(d)/f).write_bytes(b'fixture')
            vc = LiveRvc(d,512,socket_path=Path(d)/'absent')
            self.assertEqual(ctor.call_args.kwargs['model_config']['frame_samples'],512)
            bridge = ctor.return_value
            bridge.stats.return_value.state = WorkerState.READY
            bridge.process_block.return_value = bytes(1024)
            vc.start()
            self.assertTrue(vc.ready)
            self.assertEqual(vc.process(b'AB'*512,pitch=24,mix=.25),bytes(1024))
            bridge.process_block.assert_called_once_with(b'AB'*512,replace_voice=True,pitch_semitones=12.,mix=.25)
            vc.process(b'AB'*512,mix=1,preserve=True)
            bridge.reset.assert_not_called()
            vc.process(b'AB'*512,mix=1)
            bridge.reset.assert_called_once_with('full_replacement')
            self.assertEqual(vc.process(b'AB'*512,mix=float('nan')),bytes(1024))
            vc.close()
            self.assertFalse(vc.ready)

    def test_disconnect_discards_speech(self):
        bridge = AsyncVcBridge('/missing')
        bridge._stats.state = WorkerState.READY
        bridge.process_block(b'AB'*512)
        bridge._inbound.append(object())
        before = bridge.stats().generation_id
        bridge._close_socket()
        self.assertFalse(bridge._outbound or bridge._inbound)
        self.assertGreater(bridge.stats().generation_id,before)

    def test_reject_wrong_ack(self):
        bridge = AsyncVcBridge('/missing')
        from voicerig.vc_protocol import ProtocolError
        with patch('voicerig.vc_bridge.send_frame'),patch('voicerig.vc_bridge.recv_frame',
                return_value=Frame(MsgType.READY,dict(frame_samples=480,backend='rvc_v2_onnx_fp16'))):
            from unittest.mock import Mock
            with self.assertRaises(ProtocolError):
                bridge._send_load_model(Mock(),dict(backend='rvc_v2_onnx_fp16'))

    def test_no_per_hop_smi_and_obsolete_audio_rejected(self):
        with patch('vc_worker_cuda.probe_cuda_device',return_value=object()):
            server = VcWorkerServer()
        server.state=WorkerState.READY
        server.pipeline=SimpleNamespace(cfg=RvcV2Config(),reset=lambda:None,
            device_info=SimpleNamespace(vram_used_mb=42),
            process_hop_48k=lambda x,**kwargs:(-x,1.0))
        with patch('vc_worker_cuda.query_nvidia_smi',side_effect=AssertionError):
            meta=dict(generation_id=2,seq_id=1,sample_count=512)
            reply,_,out=server.handle_frame(Frame(MsgType.AUDIO_IN,meta,b'\x01\x00'*512))
            self.assertEqual(reply,MsgType.AUDIO_OUT)
            self.assertEqual(out,b'\xff\xff'*512)
            meta['generation_id']=1
            self.assertEqual(server.handle_frame(Frame(MsgType.AUDIO_IN,meta,b'AB'*512))[0],MsgType.ERROR)

    def test_no_cadence_drift_or_stale_audio(self):
        for n in (480,512):
            pipe=RvcV2CudaPipeline.__new__(RvcV2CudaPipeline)
            pipe.cfg=RvcV2Config(frame_samples_48k=n)
            pipe._block_48k=3840
            pipe._block_16k=1280
            pipe._right_16k=320
            pipe._fade_48k=480
            pipe._sola_tail=np.zeros(480,dtype=np.float32)
            pipe._dry_context=np.zeros(20160,dtype=np.float32)
            pipe._ring_16k=np.zeros(6720,dtype=np.float32)
            pipe._resamp_out=SimpleNamespace(reset=lambda:None)
            pipe._resamp_in=SimpleNamespace(reset=lambda:None,process=lambda x:x[::3],group_delay_samples_48k=31)
            windows=[]
            def infer(x,**kw):
                windows.append(x[-1280:].copy())
                return np.full(20160,.25,dtype=np.float32)
            pipe._infer_window_16k=infer
            pipe.reset()
            x=np.arange(n*120,dtype=np.float32)/100000
            for i,hop in enumerate(x.reshape(-1,n)):
                out,_=pipe.process_hop_48k(hop)
                self.assertEqual(len(out),n)
                if i>10:
                    self.assertTrue(np.allclose(out,.25))
            np.testing.assert_array_equal(np.concatenate(windows),x[::3])
            pipe.reset()
            self.assertFalse(pipe._dry_context.any())
            self.assertFalse(pipe._ring_16k.any())
            self.assertFalse(pipe.process_hop_48k(x[:n],mix=0)[0].any())
            with self.assertRaises(CudaWorkerError):
                pipe.process_hop_48k(x[:n],mix=-1)
