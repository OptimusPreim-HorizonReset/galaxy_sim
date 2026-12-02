const RAW_ELEMENTS = [
    [2, 'He', 'Helium', 4.002602],
    [3, 'Li', 'Lithium', 6.94],
    [4, 'Be', 'Beryllium', 9.0121831],
    [5, 'B', 'Boron', 10.81],
    [6, 'C', 'Carbon', 12.011],
    [7, 'N', 'Nitrogen', 14.007],
    [8, 'O', 'Oxygen', 15.999],
    [9, 'F', 'Fluorine', 18.998403162],
    [10, 'Ne', 'Neon', 20.1797],
    [11, 'Na', 'Sodium', 22.98976928],
    [12, 'Mg', 'Magnesium', 24.305],
    [13, 'Al', 'Aluminium', 26.9815384],
    [14, 'Si', 'Silicon', 28.085],
    [15, 'P', 'Phosphorus', 30.973761998],
    [16, 'S', 'Sulfur', 32.06],
    [17, 'Cl', 'Chlorine', 35.45],
    [18, 'Ar', 'Argon', 39.95],
    [19, 'K', 'Potassium', 39.0983],
    [20, 'Ca', 'Calcium', 40.078],
    [21, 'Sc', 'Scandium', 44.955907],
    [22, 'Ti', 'Titanium', 47.867],
    [23, 'V', 'Vanadium', 50.9415],
    [24, 'Cr', 'Chromium', 51.9961],
    [25, 'Mn', 'Manganese', 54.938043],
    [26, 'Fe', 'Iron', 55.845],
    [27, 'Co', 'Cobalt', 58.933194],
    [28, 'Ni', 'Nickel', 58.6934],
    [29, 'Cu', 'Copper', 63.546],
    [30, 'Zn', 'Zinc', 65.38],
    [31, 'Ga', 'Gallium', 69.723],
    [32, 'Ge', 'Germanium', 72.630],
    [33, 'As', 'Arsenic', 74.921595],
    [34, 'Se', 'Selenium', 78.971],
    [35, 'Br', 'Bromine', 79.904],
    [36, 'Kr', 'Krypton', 83.798],
    [37, 'Rb', 'Rubidium', 85.4678],
    [38, 'Sr', 'Strontium', 87.62],
    [39, 'Y', 'Yttrium', 88.905838],
    [40, 'Zr', 'Zirconium', 91.222],
    [41, 'Nb', 'Niobium', 92.90637],
    [42, 'Mo', 'Molybdenum', 95.95],
    [43, 'Tc', 'Technetium', 97],
    [44, 'Ru', 'Ruthenium', 101.07],
    [45, 'Rh', 'Rhodium', 102.90549],
    [46, 'Pd', 'Palladium', 106.42],
    [47, 'Ag', 'Silver', 107.8682],
    [48, 'Cd', 'Cadmium', 112.414],
    [49, 'In', 'Indium', 114.818],
    [50, 'Sn', 'Tin', 118.710],
    [51, 'Sb', 'Antimony', 121.760],
    [52, 'Te', 'Tellurium', 127.60],
    [53, 'I', 'Iodine', 126.90447],
    [54, 'Xe', 'Xenon', 131.293],
    [55, 'Cs', 'Caesium', 132.90545196],
    [56, 'Ba', 'Barium', 137.327],
    [57, 'La', 'Lanthanum', 138.90547],
    [58, 'Ce', 'Cerium', 140.116],
    [59, 'Pr', 'Praseodymium', 140.90766],
    [60, 'Nd', 'Neodymium', 144.242],
    [61, 'Pm', 'Promethium', 145],
    [62, 'Sm', 'Samarium', 150.36],
    [63, 'Eu', 'Europium', 151.964],
    [64, 'Gd', 'Gadolinium', 157.249],
    [65, 'Tb', 'Terbium', 158.925354],
    [66, 'Dy', 'Dysprosium', 162.500],
    [67, 'Ho', 'Holmium', 164.930329],
    [68, 'Er', 'Erbium', 167.259],
    [69, 'Tm', 'Thulium', 168.934219],
    [70, 'Yb', 'Ytterbium', 173.045],
    [71, 'Lu', 'Lutetium', 174.96669],
    [72, 'Hf', 'Hafnium', 178.486],
    [73, 'Ta', 'Tantalum', 180.94788],
    [74, 'W', 'Tungsten', 183.84],
    [75, 'Re', 'Rhenium', 186.207],
    [76, 'Os', 'Osmium', 190.23],
    [77, 'Ir', 'Iridium', 192.217],
    [78, 'Pt', 'Platinum', 195.084],
    [79, 'Au', 'Gold', 196.966570],
    [80, 'Hg', 'Mercury', 200.592],
    [81, 'Tl', 'Thallium', 204.38],
    [82, 'Pb', 'Lead', 207.2],
    [83, 'Bi', 'Bismuth', 208.98040],
    [84, 'Po', 'Polonium', 209],
    [85, 'At', 'Astatine', 210],
    [86, 'Rn', 'Radon', 222],
    [87, 'Fr', 'Francium', 223],
    [88, 'Ra', 'Radium', 226],
    [89, 'Ac', 'Actinium', 227],
    [90, 'Th', 'Thorium', 232.0377],
    [91, 'Pa', 'Protactinium', 231.03588],
    [92, 'U', 'Uranium', 238.02891],
    [93, 'Np', 'Neptunium', 237],
    [94, 'Pu', 'Plutonium', 244],
    [95, 'Am', 'Americium', 243],
    [96, 'Cm', 'Curium', 247],
    [97, 'Bk', 'Berkelium', 247],
    [98, 'Cf', 'Californium', 251],
    [99, 'Es', 'Einsteinium', 252],
    [100, 'Fm', 'Fermium', 257],
    [101, 'Md', 'Mendelevium', 258],
    [102, 'No', 'Nobelium', 259],
    [103, 'Lr', 'Lawrencium', 262],
    [104, 'Rf', 'Rutherfordium', 267],
    [105, 'Db', 'Dubnium', 270],
    [106, 'Sg', 'Seaborgium', 269],
    [107, 'Bh', 'Bohrium', 270],
    [108, 'Hs', 'Hassium', 270],
    [109, 'Mt', 'Meitnerium', 278],
    [110, 'Ds', 'Darmstadtium', 281],
    [111, 'Rg', 'Roentgenium', 281],
    [112, 'Cn', 'Copernicium', 285],
    [113, 'Nh', 'Nihonium', 286],
    [114, 'Fl', 'Flerovium', 289],
    [115, 'Mc', 'Moscovium', 289],
    [116, 'Lv', 'Livermorium', 293],
    [117, 'Ts', 'Tennessine', 293],
    [118, 'Og', 'Oganesson', 294]
];

const HELIUM_ATOMIC_MASS = RAW_ELEMENTS[0][3];
const COUNT_EXPONENT = 0.82;
const inverseMassSum = RAW_ELEMENTS.reduce((sum, element) => sum + 1 / element[3], 0);

function periodicPosition(atomicNumber) {
    if (atomicNumber === 2) return { period: 1, group: 18, block: 's' };
    if (atomicNumber <= 10) {
        return {
            period: 2,
            group: [1, 2, 13, 14, 15, 16, 17, 18][atomicNumber - 3],
            block: atomicNumber <= 4 ? 's' : 'p'
        };
    }
    if (atomicNumber <= 18) {
        return {
            period: 3,
            group: [1, 2, 13, 14, 15, 16, 17, 18][atomicNumber - 11],
            block: atomicNumber <= 12 ? 's' : 'p'
        };
    }
    if (atomicNumber <= 36) {
        const group = atomicNumber - 18;
        return { period: 4, group, block: group <= 2 ? 's' : group <= 12 ? 'd' : 'p' };
    }
    if (atomicNumber <= 54) {
        const group = atomicNumber - 36;
        return { period: 5, group, block: group <= 2 ? 's' : group <= 12 ? 'd' : 'p' };
    }
    if (atomicNumber <= 71) {
        if (atomicNumber <= 57) return { period: 6, group: atomicNumber - 54, block: 'd' };
        return { period: 6, group: atomicNumber - 54, block: 'f' };
    }
    if (atomicNumber <= 86) {
        const group = atomicNumber - 68;
        return { period: 6, group, block: group <= 12 ? 'd' : 'p' };
    }
    if (atomicNumber <= 89) {
        return { period: 7, group: atomicNumber - 86, block: 'd' };
    }
    if (atomicNumber <= 103) {
        return { period: 7, group: atomicNumber - 86, block: 'f' };
    }
    const group = atomicNumber - 100;
    return { period: 7, group, block: group <= 12 ? 'd' : 'p' };
}

export const ELEMENTAL_SPECIES = Object.freeze(RAW_ELEMENTS.map(
    ([atomicNumber, symbol, name, atomicMass], index) => {
        const position = periodicPosition(atomicNumber);
        return Object.freeze({
            atomicNumber,
            symbol,
            name,
            atomicMass,
            relativeMass: atomicMass / HELIUM_ATOMIC_MASS,
            period: position.period,
            group: position.group,
            block: position.block,
            catalogueAngle: 2 * Math.PI * index / RAW_ELEMENTS.length,
            spawnWeight: (1 / atomicMass) / inverseMassSum
        });
    }
));

export const HELIUM_MASS = HELIUM_ATOMIC_MASS;
export const ELEMENT_COUNT_EXPONENT = COUNT_EXPONENT;
export const MAX_DIRECT_GAS_ATOMIC_NUMBER = 26;

export function getElementByAtomicNumber(atomicNumber) {
    if (!Number.isInteger(atomicNumber) || atomicNumber < 2 || atomicNumber > 118) {
        throw new RangeError(`Element atomic number must be in [2, 118]: ${atomicNumber}`);
    }
    return ELEMENTAL_SPECIES[atomicNumber - 2];
}

export function selectElementSpecies(random = Math.random, maxAtomicNumber = 118) {
    if (!Number.isInteger(maxAtomicNumber) || maxAtomicNumber < 2 || maxAtomicNumber > 118) {
        throw new RangeError(`Maximum selectable atomic number must be in [2, 118]: ${maxAtomicNumber}`);
    }
    const sample = random();
    if (!Number.isFinite(sample) || sample < 0 || sample >= 1) {
        throw new RangeError(`Element-selection sample must be in [0, 1): ${sample}`);
    }
    const candidates = ELEMENTAL_SPECIES.filter((element) => element.atomicNumber <= maxAtomicNumber);
    const totalWeight = candidates.reduce((sum, element) => sum + element.spawnWeight, 0);
    let cumulative = 0;
    for (const element of candidates) {
        cumulative += element.spawnWeight / totalWeight;
        if (sample < cumulative) return element;
    }
    return candidates[candidates.length - 1];
}

export function getElementSpawnProfile(atomicNumber, heliumCount) {
    if (!Number.isInteger(heliumCount) || heliumCount < 100 || heliumCount > 120) {
        throw new RangeError(`Helium anchor count must be an integer in [100, 120]: ${heliumCount}`);
    }
    const element = getElementByAtomicNumber(atomicNumber);
    const count = Math.max(
        2,
        Math.min(
            120,
            Math.round(heliumCount * (HELIUM_MASS / element.atomicMass) ** COUNT_EXPONENT)
        )
    );
    const radiusFactor = (HELIUM_MASS / element.atomicMass) ** 0.5;
    const orientation = [
        Math.cos(element.catalogueAngle),
        0,
        Math.sin(element.catalogueAngle)
    ];

    return {
        ...element,
        count,
        clusterMass: count * element.relativeMass,
        radiusFactor,
        orientation
    };
}
