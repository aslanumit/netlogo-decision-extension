/* The teacher's rollouts outside NetLogo (see teacher.py, which compiles and calls this file).
 *
 * It repeats, for one state, what collect-example does with the library's cognitive model: K
 * rollouts for each first action, random actions after it. The procedures it follows are setup, go,
 * act and death of "Wolf Sheep Predation - Micro-Sims Cognitive Model.nlogox" and eat-grass and
 * eat-sheep of actions.nls:
 *   - every tick the living animals act in a random order; the others always act at random;
 *   - an action turns by -30, 0 or 30 degrees, moves 1 patch (cost 1) and eats;
 *   - a sheep eats the grass of its patch; a patch outside the view gets its grass by the density
 *     of the visible grass when a sheep first lands on it;
 *   - a wolf eats one sheep of its patch, drawn at random, and gains a share of its energy;
 *   - the animal itself dies when it is eaten or when its energy is below 0 after the tick; that
 *     tick's reward is the death penalty and the rollout ends;
 *   - rewards are discounted per tick.
 * Not repeated: the removal of animals at the edge of the cognitive model's world, which cannot be
 * reached within the lengths that teacher.py allows.
 *
 * License: CC BY-NC-SA 3.0, as the NetLogo models it follows (Copyright 2024 Uri Wilensky).
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define REACH 14 /* the grid covers patches -REACH .. REACH around the animal's own patch */
#define WIDTH (2 * REACH + 1)
#define MAX_ANIMALS 512

enum { BARE = 0, GRASS = 1, UNKNOWN = 2 };
enum { WOLF = 0, SHEEP = 1 };
enum { OK = 0, TOO_MANY_ANIMALS = 1, OUTSIDE_GRID = 2 };

typedef struct {
  uint64_t a, b;
} rng_t; /* xoroshiro128+ */

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next_random(rng_t *r) {
  uint64_t a = r->a, b = r->b, result = a + b;
  b ^= a;
  r->a = rotl(a, 24) ^ b ^ (b << 16);
  r->b = rotl(b, 37);
  return result;
}

static uint32_t below(rng_t *r, uint32_t n) {
  return (uint32_t)(((next_random(r) >> 32) * (uint64_t)n) >> 32);
}

static uint64_t splitmix(uint64_t *state) {
  uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

/* The grid cell of a point, or -1. NetLogo rounds coordinates to patches with halves going up. */
static int cell_of(double x, double y) {
  int column = (int)floor(x + 0.5) + REACH, row = (int)floor(y + 0.5) + REACH;
  if (column < 0 || column >= WIDTH || row < 0 || row >= WIDTH) return -1;
  return row * WIDTH + column;
}

/* animals: n rows of x, y, heading, kind (WOLF or SHEEP), relative to the centre of the animal's
 * own patch; row 0 is the animal itself. ground: WIDTH * WIDTH cells, row by row from the south.
 * out: for the first actions left, straight, right: mean reward, variance, share of deaths. */
int teacher(int n, const double *animals, const int8_t *ground, double energy, double others_energy,
            double grass_density, double sheep_gain, double wolf_gain, int length, double discount,
            double death_penalty, long rollouts, uint64_t seed, double *out) {
  static const double RADIANS = 3.14159265358979323846 / 180.0;
  double step_x[MAX_ANIMALS][12], step_y[MAX_ANIMALS][12]; /* by heading, in steps of 30 degrees */
  int kind[MAX_ANIMALS], start_cell[MAX_ANIMALS];
  if (n > MAX_ANIMALS) return TOO_MANY_ANIMALS;
  for (int i = 0; i < n; i++) {
    const double *row = animals + 4 * i;
    kind[i] = (int)row[3];
    start_cell[i] = cell_of(row[0], row[1]);
    if (start_cell[i] < 0) return OUTSIDE_GRID;
    for (int k = 0; k < 12; k++) {
      step_x[i][k] = sin((row[2] + 30 * k) * RADIANS);
      step_y[i][k] = cos((row[2] + 30 * k) * RADIANS);
    }
  }
  uint64_t density = (uint64_t)(grass_density * 4294967296.0);
  rng_t rng;
  rng.a = splitmix(&seed);
  rng.b = splitmix(&seed);

  for (int first = 0; first < 3; first++) {
    double sum = 0, sum_of_squares = 0;
    long deaths = 0;
    for (long rollout = 0; rollout < rollouts; rollout++) {
      int8_t grid[WIDTH * WIDTH];
      double x[MAX_ANIMALS], y[MAX_ANIMALS], animal_energy[MAX_ANIMALS];
      int direction[MAX_ANIMALS], alive[MAX_ANIMALS], cell[MAX_ANIMALS];
      memcpy(grid, ground, sizeof grid);
      for (int i = 0; i < n; i++) {
        x[i] = animals[4 * i];
        y[i] = animals[4 * i + 1];
        cell[i] = start_cell[i];
        direction[i] = 0;
        alive[i] = 1;
        animal_energy[i] = i == 0 ? energy : others_energy;
      }
      double reward = 0, factor = 1;
      for (int tick = 0; tick < length; tick++) {
        int order[MAX_ANIMALS], living = 0;
        double change = 0; /* of the animal's own energy in this tick */
        for (int i = 0; i < n; i++)
          if (alive[i]) order[living++] = i;
        for (int j = 0; j < living; j++) {
          int drawn = j + (int)below(&rng, (uint32_t)(living - j)), i = order[drawn];
          order[drawn] = order[j];
          if (!alive[i]) continue; /* eaten earlier in this tick */
          int action = i == 0 && tick == 0 ? first : (int)below(&rng, 3);
          direction[i] = (direction[i] + action + 11) % 12;
          x[i] += step_x[i][direction[i]];
          y[i] += step_y[i][direction[i]];
          int c = cell_of(x[i], y[i]);
          if (c < 0) return OUTSIDE_GRID;
          cell[i] = c;
          double gain = 0;
          if (kind[i] == SHEEP) {
            if (grid[c] == UNKNOWN) grid[c] = (next_random(&rng) >> 32) < density ? GRASS : BARE;
            if (grid[c] == GRASS) {
              grid[c] = BARE;
              gain = sheep_gain;
            }
          } else {
            int prey[MAX_ANIMALS], found = 0;
            for (int s = 0; s < n; s++)
              if (kind[s] == SHEEP && alive[s] && cell[s] == c) prey[found++] = s;
            if (found > 0) {
              int eaten = prey[found == 1 ? 0 : below(&rng, (uint32_t)found)];
              alive[eaten] = 0;
              gain = floor(wolf_gain * animal_energy[eaten] + 0.5);
            }
          }
          animal_energy[i] += gain - 1;
          if (i == 0) change = gain - 1;
        }
        if (animal_energy[0] < 0) alive[0] = 0;
        if (!alive[0]) {
          reward += death_penalty * factor;
          deaths++;
          break;
        }
        reward += change * factor;
        factor *= discount;
      }
      sum += reward;
      sum_of_squares += reward * reward;
    }
    double mean = sum / rollouts, variance = sum_of_squares / rollouts - mean * mean;
    out[3 * first] = mean;
    out[3 * first + 1] = variance > 0 ? variance : 0; /* rounding can make it slightly negative */
    out[3 * first + 2] = (double)deaths / rollouts;
  }
  return OK;
}
