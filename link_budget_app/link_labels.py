"""Shared Chinese field labels for the interface and Excel exports."""
RF_LABELS = {'power': '发射功率', 'tx_feed_loss': '发射馈线损耗', 'nf': '接收机噪声系数 NF', 'rx_feed_loss': '接收馈线损耗',
             'eirp': 'EIRP', 'gt': 'G/T', 'gain': '实测增益'}

END_FIELDS = {
    'height_msl':('天线中心海拔','m'), 'latitude':('纬度','°'), 'longitude':('经度','°'),
    'pointing_error_deg':('指向误差','°'), 'beamwidth_deg':('主瓣宽度','°'),
    'eirp':('直接 EIRP','dBm'), 'gt':('直接 G/T','dB/K'), 'backoff':('功率回退','dB'),
    'feed_temperature':('馈线物理温度','K'), 'antenna_noise':('天线其他噪声','K'),
    'surface_rms_m':('反射面 RMS','m'),
}
ANTENNA_FIELDS = {
    'diameter_m':('反射面口径','m'), 'aperture_efficiency_pct':('孔径效率','%'),
    'horn_width_m':('喇叭宽度','m'), 'horn_height_m':('喇叭高度','m'), 'fixed_gain_dbi':('固定增益','dBi'),
    'element_count':('阵元数',''), 'element_gain_dbi':('单阵元增益','dBi'), 'element_spacing_lambda':('阵元间距','λ'),
    'array_efficiency_pct':('阵列效率','%'), 'scan_loss_db':('阵列损耗','dB'),
}
ENV_FIELDS = {
    'distance_km':('链路距离','km'), 'reference_altitude':('大气参考海拔','m'),
    'site_latitude':('站点纬度','°'), 'temperature':('参考温度','K'), 'total_pressure':('参考总气压','hPa'),
    'water_vapour_density':('参考水汽密度','g/m³'), 'temperature_lapse':('温度递减率','K/km'),
    'fog_thickness_m':('雾层厚度','m'),
    'water_scale_height':('水汽标高','km'), 'ground_brightness':('地表景物亮温','K'),
}
REQ_FIELDS = {
    'rate_mbps':('速率','Mbps'), 'modulation':('调制编码','text'), 'bandwidth_mhz':('接收带宽','MHz'),
    'required_snr':('所需 SNR','dB'), 'extra_loss':('额外衰减','dB'), 'beam_loss':('波束损耗','dB'),
    'receiver_threshold':('规格表门限','dBm'), 'coverage':('覆盖角','°'), 'guide_threshold':('导引检测门限','dBm'),
    'bits_per_symbol':('每符号比特数',''), 'phy_efficiency':('物理层效率',''), 'bandwidth_factor':('带宽系数',''),
}
SCAN_FIELDS = {'distance_km':'距离 (km)', 'height_b_m':'B 端海拔 (m)', 'diameter_a_m':'A 端口径 (m)',
               'diameter_b_m':'B 端口径 (m)', 'pointing_a_deg':'A 端指向误差 (°)', 'pointing_b_deg':'B 端指向误差 (°)'}

FIELD_LABELS = {key: label for fields in (END_FIELDS, ANTENNA_FIELDS, ENV_FIELDS, REQ_FIELDS)
                for key, (label, _) in fields.items()}
FIELD_LABELS.update(platform='平台', modulation_template='所选调制模板', modulation_level='所选档位',
                    gain_curve='天线增益曲线', rate_profiles='设备速率规格表',
                    reference_gain='参考频点增益', reference_frequency='参考频率',
                    ground_height_m='站点地面海拔', polarization_deg='极化倾角', clearance_m='地表余隙',
                    rain_intensity='雨强', rain_bottom_m='雨层底海拔', rain_top_m='雨层顶海拔',
                    fog_intensity='雾液态水密度', fog_bottom_m='雾层底海拔', fog_top_m='雾层顶海拔',
                    rate_options='速率档', frequency='频率', target='目标余量', limit='距离上限')
SCAN_COLUMN_LABELS = {**SCAN_FIELDS, 'frequency_ghz': '频率 (GHz)', 'f_min_ghz': '低谷频率 (GHz)',
                      'minimum_loss_db': '低谷等效损耗 (dB)', 'minimum_index': '最低点索引',
                      'f_left_ghz': '低谷左端 (GHz)', 'f_right_ghz': '低谷右端 (GHz)',
                      'width_ghz': '低谷宽度 (GHz)', 'edge_clipped': '低谷触及边界', 'no_interior_valley': '无内部低谷'}
