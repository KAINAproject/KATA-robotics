"""Read-only live RGB-D capture and the existing tabletop calibration method."""
from contextlib import contextmanager
import threading
import time
import numpy as np
from policies.dp3.shared_memory import SharedMemoryFrameStore, FrameSequenceUnavailable
from policies.common.shared_memory import SharedMemoryRgbReader
from kaina_policy.foreground_pointcloud import rigid_matrix


class LiveCameras:
    def __init__(self, config):
        self.config = config
        self.depth = {s:SharedMemoryFrameStore(config[s],921600,ring_slots=16)
                      for s in ('d435','gemini336') if s in config}
        self.rgb = SharedMemoryRgbReader(config['d435'], include_depth=True)

    def close(self):
        self.rgb.close()
        for reader in self.depth.values():
            if reader.shm is not None:
                reader.shm.close();reader.shm=None

    def _validate(self, camera, frame):
        if frame is None:
            raise ValueError(camera+': no committed shared-memory frame')
        age = (time.monotonic_ns()-frame['monotonic_ns'])/1e6
        if not 0<=age<=self.config['max_age_ms']:
            raise ValueError(f'{camera}: stale camera frame ({age:.1f} ms)')
        calibration = frame['calibration']
        frame_id = calibration.get('point_cloud_frame')
        # Older D435 publishers omit this field; depth is already aligned to color.
        # Match SharedMemoryFrameStore's D435 compatibility without accepting a wrong frame.
        if frame_id is None and camera == 'd435' and calibration.get('source') in (None, 'd435'):
            frame_id = 'd435_color_optical_frame'
        if frame_id != camera+'_color_optical_frame':
            raise ValueError(camera+': unexpected optical frame')
        if calibration.get('recorded_depth_alignment') != 'color' or (frame['width'],frame['height'])!=(1280,720):
            raise ValueError(camera+': expected 1280x720 color-aligned depth')
        return frame

    def pair(self):
        deadline = time.monotonic()+self.config['wait_seconds']; last = None
        while time.monotonic()<deadline:
            try:
                gemini = self._validate('gemini336', self.depth['gemini336'].read(depth_only=True))
                d435 = self._validate('d435', self.depth['d435'].read(depth_only=True,timestamp_ns=gemini['timestamp_ns'],
                                                     max_delta_ns=int(self.config['max_skew_ms']*1e6)))
                if abs(gemini['timestamp_ns']-d435['timestamp_ns'])/1e6>self.config['max_skew_ms']:
                    raise ValueError('Camera pair exceeds skew limit')
                return {'d435':d435,'gemini336':gemini}
            except (ValueError,FrameSequenceUnavailable,RuntimeError) as exc:
                last = exc;time.sleep(.04)
        raise ValueError('Live camera pair unavailable: '+str(last))

    def d435_scene(self, *, after_ns=None, stop=None, depth_only=False):
        deadline = time.monotonic() + self.config['wait_seconds']
        last = None
        while time.monotonic() < deadline:
            if stop is not None and stop.is_set():
                raise InterruptedError('Stopped while waiting for a fresh D435 frame')
            try:
                raw = self.depth['d435'].read(depth_only=True) if depth_only else self.rgb.read()
                frame = self._validate('d435', raw)
                if after_ns is not None and frame['monotonic_ns'] <= after_ns:
                    raise ValueError('D435: waiting for a frame after the handover pose')
                if not frame.get('depth_z16') or (not depth_only and not frame.get('color')):
                    raise ValueError('D435: missing requested image payload')
                return frame
            except (ValueError, RuntimeError) as exc:
                last = exc
                time.sleep(.04)
        raise ValueError('Live D435 RGB-D unavailable: '+str(last))

    def calibrate(self, metadata):
        from kaina_policy.integrations.table_alignment import TableInputAlignment
        alignment = TableInputAlignment({'capture_seconds':self.config['calibration_seconds']})
        stopping = threading.Event(); errors=[]
        def pump():
            while not stopping.wait(.04):
                try:
                    frame = self._validate('d435', self.rgb.read())
                    image = {**frame,'data':frame['color'],'format':'jpeg','frame_id':'d435_color_optical_frame'}
                    alignment.cache_frame('d435',image)
                except Exception as exc:
                    errors[:]=[str(exc)]
        worker = threading.Thread(target=pump,daemon=True);worker.start()
        try:
            result=alignment.estimate({'camera':'d435','robot_from_d435':metadata['robot_from_d435']})['live']
            result['robot_root_frame']=metadata['robot_root_frame']
            result['ee_frame']='table_center_900x600_v1'
            return result
        except Exception as exc:
            raise ValueError(str(exc)+('; '+errors[-1] if errors else '')) from exc
        finally:
            stopping.set();worker.join(timeout=1)

    def validate_calibration(self, calibration, frames):
        from kaina_policy.integrations.table_alignment import TableInputAlignment
        TableInputAlignment.validate_live(calibration)
        if calibration.get('robot_root_frame')!='R_shoulder_pitch_v4.0' or calibration['camera']!='d435':
            raise ValueError('Calibration must use the native v4 root and D435')
        if calibration['camera_session_id']!=frames['d435']['session_id']:
            raise ValueError('D435 restarted after calibration; calibrate again')
        age=(time.time_ns()-int(calibration['calibrated_at_ns']))/1e9
        if not 0<=age<=600:
            raise ValueError('Table calibration is older than 10 minutes; calibrate again')
        return rigid_matrix(calibration['robot_from_table'])

    def status(self):
        result={}
        for camera,reader in self.depth.items():
            try:
                frame=reader.read(depth_only=True)
                self._validate(camera,frame)
                result[camera]={'status':'ok','sequence':frame['sequence'],'session_id':frame['session_id'],
                                'age_ms':(time.monotonic_ns()-frame['monotonic_ns'])/1e6}
            except Exception as exc:
                result[camera]={'status':'unavailable','error':str(exc)}
        return result
