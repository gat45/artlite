$d = Get-PnpDevice | Where-Object { $_.FriendlyName -like '*Compute Accelerator*' -or $_.FriendlyName -like '*NPU*' }
$d | Select-Object Status, FriendlyName, InstanceId | Format-List
foreach ($x in $d) {
  try { (Get-PnpDeviceProperty -InstanceId $x.InstanceId -KeyName DEVPKEY_Device_DriverVersion).Data } catch {}
  try { (Get-PnpDeviceProperty -InstanceId $x.InstanceId -KeyName DEVPKEY_Device_DriverDate).Data } catch {}
}
