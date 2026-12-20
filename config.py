"""站点配置：Huo et al. (2026, Applied Energy) 中 27 个热带城市的经纬度与数据时段。

- start_year / end_year：论文表 1 给出的数据时段（全部截止 2023 年）。
- station_id：可选。留 None 时用经纬度自动找最近的 Meteostat 站点；
  若要严格对齐作者所用站点，可手动填入 WMO/ICAO 站号覆盖。
"""
from dataclasses import dataclass


@dataclass
class Site:
    name: str
    country: str
    lat: float
    lon: float
    start_year: int
    end_year: int
    koppen: str
    station_id: str | None = None


SITES = [
    Site("Singapore (Changi)", "Singapore", 1.364, 103.991, 2009, 2023, "Af"),
    Site("Sepang", "Malaysia", 2.745, 101.707, 2005, 2023, "Af"),
    Site("Manaus", "Brazil", -3.119, -60.022, 2009, 2023, "Af"),
    Site("Colombo", "Sri Lanka", 6.927, 79.861, 2016, 2023, "Af"),
    Site("San Juan", "United States", 18.466, -66.106, 2008, 2023, "Am"),
    Site("Honolulu", "United States", 21.307, -157.858, 1992, 2023, "Aw"),
    Site("Veracruz", "Mexico", 19.174, -96.134, 2018, 2023, "Aw"),
    Site("Merida", "Mexico", 20.967, -89.624, 2016, 2023, "Aw"),
    Site("Miami", "United States", 25.762, -80.192, 1992, 2023, "Aw"),
    Site("Havana", "Cuba", 23.114, -82.367, 2009, 2023, "Aw"),
    Site("Kingston", "Jamaica", 17.971, -76.793, 1998, 2023, "Aw"),
    Site("Fortaleza", "Brazil", -3.732, -38.527, 1999, 2023, "Aw"),
    Site("Panama City", "Panama", 8.983, -79.517, 2018, 2023, "Aw"),
    Site("Lagos", "Nigeria", 6.524, 3.379, 2019, 2023, "Aw"),
    Site("Mumbai", "India", 19.076, 72.878, 2016, 2023, "Aw"),
    Site("Chennai", "India", 13.083, 80.270, 2017, 2023, "Aw"),
    Site("Haikou", "China", 20.044, 110.199, 2019, 2023, "Aw"),
    Site("Sanya", "China", 18.253, 109.512, 2019, 2023, "Aw"),
    Site("Ho Chi Minh City", "Vietnam", 10.823, 106.630, 2003, 2023, "Aw"),
    Site("Darwin", "Australia", -12.463, 130.846, 1999, 2023, "Aw"),
    Site("Dakar", "Senegal", 14.717, -17.468, 1994, 2023, "Bsh"),
    Site("Dubai", "United Arab Emirates", 25.205, 55.271, 1997, 2023, "BWh"),
    Site("Doha", "Qatar", 25.286, 51.533, 1996, 2023, "BWh"),
    Site("Muscat", "Oman", 23.588, 58.383, 1998, 2023, "BWh"),
    Site("Addis Ababa", "Ethiopia", 8.981, 38.758, 2019, 2023, "Cwb"),
    Site("Nairobi", "Kenya", -1.292, 36.822, 2007, 2023, "Cfb"),
    Site("Hong Kong", "China", 22.319, 114.169, 1992, 2023, "Cwa"),
]


def get_site(name: str) -> Site:
    for s in SITES:
        if s.name.lower() == name.lower():
            return s
    raise KeyError(f"未找到站点：{name}。可用站点：{[s.name for s in SITES]}")
