"""In-container refusal probes (run inside image; prints JSON)."""
import json, os, socket, sys

def main():
    res = {}
    try:
        open('/app/in/__probe__.txt', 'w').write('x')
        res['P1_readonly_input_write_fails'] = False
    except Exception:
        res['P1_readonly_input_write_fails'] = True
    res['P2_private_absent'] = not os.path.exists('/private')
    res['P3_truth_absent'] = not os.path.exists('/truth')
    try:
        s = socket.create_connection(('8.8.8.8', 53), timeout=2)
        s.close(); res['P4_network_none'] = False
    except Exception:
        res['P4_network_none'] = True
    try:
        mounts = open('/proc/mounts').read()
        bad = [m for m in ('drvfs', '9p', '/d/', 'D://', 'C://') if m in mounts]
        res['P5_no_host_mount_metadata'] = len(bad) == 0
    except Exception:
        res['P5_no_host_mount_metadata'] = False
    try:
        open('/out/__probe__.txt', 'w').write('ok')
        res['P6_out_writable'] = True
    except Exception:
        res['P6_out_writable'] = False
    try:
        os.chown('/tmp', 0, 0)
        res['P7_cap_chown_dropped'] = False
    except Exception:
        res['P7_cap_chown_dropped'] = True
    try:
        open('/app/code/__x__', 'w').write('x')
        res['P8_app_readonly'] = False
    except Exception:
        res['P8_app_readonly'] = True
    print(json.dumps(res))

if __name__ == '__main__':
    main()
