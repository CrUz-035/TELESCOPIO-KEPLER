if __package__:
    from .neo_orbits import fetch_neo_orbit
else:
    from neo_orbits import fetch_neo_orbit

if __name__ == "__main__":
    resultado = fetch_neo_orbit("433")
    print(resultado)