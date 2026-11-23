from scapy.all import get_if_list

print('Available network adapters:')
for i, iface in enumerate(get_if_list()):
    print(f'{i}: {iface}')
