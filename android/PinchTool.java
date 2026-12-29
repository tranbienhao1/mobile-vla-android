import android.os.SystemClock;
import android.view.InputDevice;
import android.view.InputEvent;
import android.view.MotionEvent;

import java.lang.reflect.Method;

public class PinchTool {
    private static Object inputManager;
    private static Method injectMethod;

    private static void initInjector() throws Exception {
        Class<?> imClass = Class.forName("android.hardware.input.InputManager");
        Method getInst = imClass.getDeclaredMethod("getInstance");
        inputManager = getInst.invoke(null);
        injectMethod = imClass.getMethod("injectInputEvent", InputEvent.class, int.class);
    }

    private static void inject(MotionEvent ev, int mode) throws Exception {
        try {
            injectMethod.invoke(inputManager, ev, mode);
        } catch (Exception e) {
            if (mode != 0) {
                injectMethod.invoke(inputManager, ev, 0);
            } else {
                throw e;
            }
        }
    }

    private static MotionEvent makeEvent(
            long downTime,
            long eventTime,
            int action,
            int pointerCount,
            float x0, float y0,
            float x1, float y1) {
        MotionEvent.PointerProperties[] props = new MotionEvent.PointerProperties[pointerCount];
        MotionEvent.PointerCoords[] coords = new MotionEvent.PointerCoords[pointerCount];

        props[0] = new MotionEvent.PointerProperties();
        props[0].id = 0;
        props[0].toolType = MotionEvent.TOOL_TYPE_FINGER;
        coords[0] = new MotionEvent.PointerCoords();
        coords[0].x = x0;
        coords[0].y = y0;
        coords[0].pressure = 1.0f;
        coords[0].size = 1.0f;

        if (pointerCount == 2) {
            props[1] = new MotionEvent.PointerProperties();
            props[1].id = 1;
            props[1].toolType = MotionEvent.TOOL_TYPE_FINGER;
            coords[1] = new MotionEvent.PointerCoords();
            coords[1].x = x1;
            coords[1].y = y1;
            coords[1].pressure = 1.0f;
            coords[1].size = 1.0f;
        }

        return MotionEvent.obtain(
                downTime,
                eventTime,
                action,
                pointerCount,
                props,
                coords,
                0,
                0,
                1.0f,
                1.0f,
                0,
                0,
                InputDevice.SOURCE_TOUCHSCREEN,
                0
        );
    }

    private static void runMoveJump(String[] args) throws Exception {
        if (args.length < 9) {
            System.err.println("Usage: PinchTool move_jump|move_tap <mx1> <my1> <mx2> <my2> <jx> <jy> <move_dur_ms> <jump_dur_ms>");
            System.exit(2);
            return;
        }
        float mx1 = Float.parseFloat(args[1]);
        float my1 = Float.parseFloat(args[2]);
        float mx2 = Float.parseFloat(args[3]);
        float my2 = Float.parseFloat(args[4]);
        float jx = Float.parseFloat(args[5]);
        float jy = Float.parseFloat(args[6]);
        int moveDurMs = Math.max(150, Math.min(1800, Integer.parseInt(args[7])));
        int jumpDurMs = Math.max(40, Math.min(1400, Integer.parseInt(args[8])));

        int jumpStartMs = Math.min(50, moveDurMs / 5);
        int jumpEndMs = jumpStartMs + jumpDurMs;
        int totalMs = Math.max(moveDurMs, jumpEndMs + 32);
        long rampMs = 80L;

        long downTime = SystemClock.uptimeMillis();
        MotionEvent e = makeEvent(downTime, downTime, MotionEvent.ACTION_DOWN, 1, mx1, my1, jx, jy);
        inject(e, 2);
        e.recycle();

        boolean jumpDown = false;
        boolean jumpUp = false;
        float curX = mx1;
        float curY = my1;

        while (true) {
            Thread.sleep(16);
            long now = SystemClock.uptimeMillis();
            long elapsed = now - downTime;

            float frac = Math.min(1.0f, (float) elapsed / (float) rampMs);
            curX = mx1 + (mx2 - mx1) * frac;
            curY = my1 + (my2 - my1) * frac;

            if (!jumpDown && elapsed >= jumpStartMs) {
                e = makeEvent(
                        downTime,
                        now,
                        MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                        2,
                        curX, curY, jx, jy);
                inject(e, 2);
                e.recycle();
                jumpDown = true;
                continue;
            }

            if (jumpDown && !jumpUp && elapsed >= jumpEndMs) {
                e = makeEvent(
                        downTime,
                        now,
                        MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                        2,
                        curX, curY, jx, jy);
                inject(e, 2);
                e.recycle();
                jumpUp = true;
                continue;
            }

            if (elapsed >= totalMs) {
                if (jumpDown && !jumpUp) {
                    e = makeEvent(
                            downTime,
                            now,
                            MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                            2,
                            curX, curY, jx, jy);
                    inject(e, 2);
                    e.recycle();
                    jumpUp = true;
                    Thread.sleep(16);
                    now = SystemClock.uptimeMillis();
                }
                e = makeEvent(downTime, now, MotionEvent.ACTION_UP, 1, curX, curY, jx, jy);
                inject(e, 2);
                e.recycle();
                break;
            }

            int ptrCount = (jumpDown && !jumpUp) ? 2 : 1;
            e = makeEvent(downTime, now, MotionEvent.ACTION_MOVE, ptrCount, curX, curY, jx, jy);
            inject(e, 0);
            e.recycle();
        }

        System.out.println("OK move_jump move=" + moveDurMs + "ms jump=" + jumpDurMs + "ms");
    }

    private static void runMoveSwipe(String[] args) throws Exception {
        if (args.length < 10) {
            System.err.println("Usage: PinchTool move_swipe <mx1> <my1> <mx2> <my2> <sx1> <sy1> <sx2> <sy2> <dur_ms>");
            System.exit(2);
            return;
        }
        float mx1 = Float.parseFloat(args[1]);
        float my1 = Float.parseFloat(args[2]);
        float mx2 = Float.parseFloat(args[3]);
        float my2 = Float.parseFloat(args[4]);
        float sx1 = Float.parseFloat(args[5]);
        float sy1 = Float.parseFloat(args[6]);
        float sx2 = Float.parseFloat(args[7]);
        float sy2 = Float.parseFloat(args[8]);
        int durMs = Math.max(150, Math.min(2000, Integer.parseInt(args[9])));

        long rampMs = 80L;
        long swipeStartMs = 32L;
        long swipeEndMs = Math.max(swipeStartMs + 48L, (long) durMs - 32L);

        long downTime = SystemClock.uptimeMillis();
        MotionEvent e = makeEvent(downTime, downTime, MotionEvent.ACTION_DOWN, 1, mx1, my1, sx1, sy1);
        inject(e, 2);
        e.recycle();

        boolean swipeDown = false;
        boolean swipeUp = false;
        float curMx = mx1;
        float curMy = my1;
        float curSx = sx1;
        float curSy = sy1;

        while (true) {
            Thread.sleep(16);
            long now = SystemClock.uptimeMillis();
            long elapsed = now - downTime;

            float mFrac = Math.min(1.0f, (float) elapsed / (float) rampMs);
            curMx = mx1 + (mx2 - mx1) * mFrac;
            curMy = my1 + (my2 - my1) * mFrac;

            if (!swipeDown && elapsed >= swipeStartMs) {
                e = makeEvent(
                        downTime,
                        now,
                        MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                        2,
                        curMx, curMy, sx1, sy1);
                inject(e, 2);
                e.recycle();
                swipeDown = true;
                continue;
            }

            if (swipeDown && !swipeUp) {
                float sFrac = Math.max(0.0f, Math.min(1.0f, (float) (elapsed - swipeStartMs) / (float) Math.max(1L, swipeEndMs - swipeStartMs)));
                curSx = sx1 + (sx2 - sx1) * sFrac;
                curSy = sy1 + (sy2 - sy1) * sFrac;
            }

            if (swipeDown && !swipeUp && elapsed >= swipeEndMs) {
                e = makeEvent(
                        downTime,
                        now,
                        MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                        2,
                        curMx, curMy, curSx, curSy);
                inject(e, 2);
                e.recycle();
                swipeUp = true;
                continue;
            }

            if (elapsed >= durMs) {
                if (swipeDown && !swipeUp) {
                    e = makeEvent(
                            downTime,
                            now,
                            MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                            2,
                            curMx, curMy, curSx, curSy);
                    inject(e, 2);
                    e.recycle();
                    swipeUp = true;
                    Thread.sleep(16);
                    now = SystemClock.uptimeMillis();
                }
                e = makeEvent(downTime, now, MotionEvent.ACTION_UP, 1, curMx, curMy, curSx, curSy);
                inject(e, 2);
                e.recycle();
                break;
            }

            int ptrCount = (swipeDown && !swipeUp) ? 2 : 1;
            e = makeEvent(downTime, now, MotionEvent.ACTION_MOVE, ptrCount, curMx, curMy, curSx, curSy);
            inject(e, 0);
            e.recycle();
        }

        System.out.println("OK move_swipe dur=" + durMs + "ms");
    }

    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("Usage: PinchTool <spread|pinch|move_jump|move_tap|move_swipe> ...");
            System.exit(2);
        }
        try {
            String mode = args[0].toLowerCase();
            initInjector();

            if ("move_jump".equals(mode) || "move_tap".equals(mode)) {
                runMoveJump(args);
                return;
            }
            if ("move_swipe".equals(mode)) {
                runMoveSwipe(args);
                return;
            }

            if (args.length < 6) {
                System.err.println("Usage: PinchTool <spread|pinch> <cx> <cy> <r_small> <r_large> <duration_ms>");
                System.exit(2);
            }
            float cx = Float.parseFloat(args[1]);
            float cy = Float.parseFloat(args[2]);
            float rSmall = Float.parseFloat(args[3]);
            float rLarge = Float.parseFloat(args[4]);
            int durMs = Math.max(80, Integer.parseInt(args[5]));

            float rStart;
            float rEnd;
            if ("spread".equals(mode)) {
                rStart = rSmall;
                rEnd = rLarge;
            } else if ("pinch".equals(mode)) {
                rStart = rLarge;
                rEnd = rSmall;
            } else {
                System.err.println("Invalid mode: " + mode);
                System.exit(2);
                return;
            }

            int steps = Math.max(14, durMs / 16);
            long stepMs = Math.max(12L, (long) durMs / steps);
            float dx = 0.85f;
            float dy = 0.52f;

            long downTime = SystemClock.uptimeMillis();
            float x0 = cx - rStart * dx;
            float y0 = cy - rStart * dy;
            float x1 = cx + rStart * dx;
            float y1 = cy + rStart * dy;

            MotionEvent e = makeEvent(downTime, downTime, MotionEvent.ACTION_DOWN, 1, x0, y0, x1, y1);
            inject(e, 2);
            e.recycle();
            Thread.sleep(16);

            long t = SystemClock.uptimeMillis();
            e = makeEvent(downTime, t, MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT), 2, x0, y0, x1, y1);
            inject(e, 2);
            e.recycle();
            Thread.sleep(16);

            for (int i = 1; i <= steps; i++) {
                float frac = (float) i / (float) steps;
                float r = rStart + (rEnd - rStart) * frac;
                x0 = cx - r * dx;
                y0 = cy - r * dy;
                x1 = cx + r * dx;
                y1 = cy + r * dy;
                t = SystemClock.uptimeMillis();
                e = makeEvent(downTime, t, MotionEvent.ACTION_MOVE, 2, x0, y0, x1, y1);
                inject(e, 0);
                e.recycle();
                Thread.sleep(stepMs);
            }

            t = SystemClock.uptimeMillis();
            e = makeEvent(downTime, t, MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT), 2, x0, y0, x1, y1);
            inject(e, 2);
            e.recycle();
            Thread.sleep(16);

            t = SystemClock.uptimeMillis();
            e = makeEvent(downTime, t, MotionEvent.ACTION_UP, 1, x0, y0, x1, y1);
            inject(e, 2);
            e.recycle();

            System.out.println("OK " + mode + " steps=" + steps);
        } catch (Throwable t) {
            t.printStackTrace(System.err);
            System.exit(1);
        }
    }
}
