from scapy.all import get_if_list, get_if_addr, get_if_hwaddr

print('Available network adapters with details:')
for i, iface in enumerate(get_if_list()):
    try:
        ip = get_if_addr(iface)
        mac = get_if_hwaddr(iface)
        print(f'{i}: {iface}')
        print(f'   IP: {ip}')
        print(f'   MAC: {mac}')
    except:
        print(f'{i}: {iface} (no details available)')
